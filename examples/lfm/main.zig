const std = @import("std");

const zml = @import("zml");
const stdx = zml.stdx;

const lfm = @import("lfm.zig");

const log = std.log.scoped(.lfm);
const Gpa = std.heap.GeneralPurposeAllocator(.{ .thread_safe = true });

const Args = struct {
    model: []const u8,
    prompt: ?[]const u8 = null,
    seqlen: u32 = 512,

    pub const help =
        \\Use lfm --model=<path> [options]
        \\
        \\ Run LFM model inference.
        \\
        \\ Options:
        \\   --model=<path>      Path to the model repository (required)
        \\   --prompt=<string>   Prompt to use for generation (default: none)
        \\   --seqlen=<number>  Sequence length (default: 512)
        \\
    ;
};

pub fn main() !void {
    var gpa: Gpa = .{};
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();

    var threaded: std.Io.Threaded = .init(allocator, .{});
    defer threaded.deinit();

    var vfs: zml.io.VFS = try .init(allocator, threaded.io());
    defer vfs.deinit();

    var http_client: std.http.Client = .{
        .allocator = allocator,
        .io = threaded.io(),
    };
    try http_client.initDefaultProxies(allocator);
    defer http_client.deinit();

    var vfs_file: zml.io.VFS.File = .init(allocator, threaded.io(), .{});
    defer vfs_file.deinit();
    try vfs.register("file", vfs_file.io());

    var vfs_https: zml.io.VFS.HTTP = try .init(allocator, threaded.io(), &http_client, .https);
    defer vfs_https.deinit();
    try vfs.register("https", vfs_https.io());

    var vfs_hf: zml.io.VFS.HF = try .auto(allocator, threaded.io(), &http_client);
    defer vfs_hf.deinit();
    try vfs.register("hf", vfs_hf.io());

    const io = vfs.io();

    const platform: *zml.Platform = try .auto(allocator, vfs.io(), .{});
    defer platform.deinit(allocator);

    log.info("\n{f}", .{platform.fmtVerbose()});

    const args = stdx.flags.parseProcessArgs(Args);

    log.info("Resolving model repository..", .{});
    const repo = try zml.safetensors.resolveModelRepo(io, args.model);

    log.info("Loading configuration...", .{});
    const parsed_config = try loadConfig(allocator, io, repo);
    defer parsed_config.deinit();
    const config = parsed_config.value;

    log.info("Initializing model...", .{});
    var registry: zml.safetensors.TensorRegistry = try .fromRepo(allocator, io, repo);
    defer registry.deinit();

    var store: zml.io.TensorStore = .fromRegistry(allocator, &registry);
    defer store.deinit();

    var model: lfm.Model = .init(allocator, store.view(), config);

    const params = InferenceParameters{ .prefill_tokens = .init(.{ .s = args.seqlen }, .u32), .decode_tokens = .init(.{ .s = 1 }, .u32), .token_index = .init(.{}, .u32), .rng = .init() };

    var progress = std.Progress.start(io, .{ .root_name = args.model });
    defer progress.end();

    var tokenizer_fut = try io.concurrent(loadTokenizer, .{ allocator, io, repo, &progress });
    // the state of the future is NOT tracked, cancel() will return the future's output if it succeeded.
    // So we have to check for null here.
    errdefer if (tokenizer_fut.any_future != null) {
        if (tokenizer_fut.cancel(io)) |tok| {
            var tokenizer = tok;
            tokenizer.deinit();
        } else |_| {}
    };

    var compilation_fut = try io.concurrent(compilePrefillAndDecode, .{ allocator, io, platform, model, params, &progress });
    errdefer if (compilation_fut.any_future != null) {
        if (compilation_fut.cancel(io)) |exe| {
            exe.deinit();
        } else |_| {}
    };

    var load_group: stdx.Io.LimitedGroup = .init(16);
    defer load_group.cancel(io);

    var load_model_fut = try io.concurrent(lfm.Model.loadBuffers, .{
        &model,
        allocator,
        io,
        platform,
        &store,
        &progress,
    });
    errdefer if (load_model_fut.any_future != null) {
        if (load_model_fut.cancel(io)) |model_buffers| {
            var mb = model_buffers;
            lfm.Model.unloadBuffers(&mb, allocator);
        } else |_| {}
    };

    const exe: InferenceExe = try compilation_fut.await(io);
    defer exe.deinit();
    var tokenizer: zml.tokenizer.Tokenizer = try tokenizer_fut.await(io);
    defer tokenizer.deinit();
    var model_buffers: zml.Bufferized(lfm.Model) = try load_model_fut.await(io);
    defer lfm.Model.unloadBuffers(&model_buffers, allocator);

    try runTest(
        allocator,
        io,
        platform,
        model,
        &model_buffers,
    );

    return generateText(
        allocator,
        io,
        platform,
        &model_buffers,
        exe,
        tokenizer,
        config,
        args,
    );
}

fn runTest(
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *zml.Platform,
    model: lfm.Model,
    model_buffers: *zml.Bufferized(lfm.Model),
) !void {
    // Load the activations.
    var registry: zml.safetensors.TensorRegistry = try .fromPath(allocator, io, "/Users/brabier/github/huggingface/transformers/lfm_activations.safetensors");
    defer registry.deinit();

    var activation_store: zml.io.TensorStore = .fromRegistry(allocator, &registry);
    defer activation_store.deinit();

    try zml.testing.testlayer(allocator, io, platform, model.embed_tokens, .forward, activation_store.view(), "embed_tokens", model_buffers.embed_tokens, 1e-1);
}

pub fn generateText(
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *zml.Platform,
    model_buffers: *zml.Bufferized(lfm.Model),
    exe: InferenceExe,
    tokenizer: zml.tokenizer.Tokenizer,
    config: lfm.Config,
    args: Args,
) !void {
    const prompt = if (args.prompt) |p| p else blk: {
        var reader = std.Io.File.stdin().reader(io, &.{});
        break :blk try reader.interface.allocRemaining(allocator, .unlimited);
    };

    log.info("✅ Prompt: {s}", .{prompt});

    const prompt_tokens: []const u32 = try tokenizePrompt(
        allocator,
        tokenizer,
        config,
        prompt,
    );
    defer allocator.free(prompt_tokens);

    // init RNG and buffers
    const seed: u128 = @intCast((try std.Io.Clock.now(.real, io)).toNanoseconds());
    var rng_buf = try zml.Tensor.Rng.initBuffer(platform, seed, io);
    defer zml.Tensor.Rng.deinitBuffer(&rng_buf);
    var generated_token_slice: zml.Slice = try .alloc(allocator, zml.Shape.init(.{ .s = 1 }, .u32));
    defer generated_token_slice.free(allocator);

    try runPrefill(allocator, io, platform, exe.prefill, model_buffers, &rng_buf, args.seqlen, prompt_tokens, &generated_token_slice);

    // Unbuffered writing of the tokens to stdout.
    var stdout = std.Io.File.stdout().writer(io, &.{});
    try runDecode(allocator, io, platform, tokenizer, exe.decode, model_buffers, &rng_buf, args.seqlen - @as(u32, @intCast(prompt_tokens.len)) - 1, prompt_tokens, generated_token_slice, config, &stdout.interface);
}

fn runPrefill(allocator: std.mem.Allocator, io: std.Io, platform: *zml.Platform, exe: zml.Exe, model_buffers: *zml.Bufferized(lfm.Model), rng_buf: *zml.Bufferized(zml.Tensor.Rng), max_seqlen: u32, prompt_tokens: []const u32, generated_token_slice: *zml.Slice) !void {
    var args = try exe.args(allocator);
    defer args.deinit(allocator);

    var results = try exe.results(allocator);
    defer results.deinit(allocator);

    // prepare device buffers for the prefill tokens and their positions
    const tokens_slice: zml.Slice = try .alloc(allocator, .init(.{max_seqlen}, .u32));
    defer tokens_slice.free(allocator);
    @memcpy(tokens_slice.items(u32)[0..prompt_tokens.len], prompt_tokens);

    var tokens_buf: zml.Buffer = try .fromSlice(io, platform, tokens_slice);
    defer tokens_buf.deinit();

    var tokens_pos_buf = try zml.Buffer.scalar(io, platform, 0, .u32);
    defer tokens_pos_buf.deinit();

    args.set(.{ model_buffers, tokens_buf, tokens_pos_buf, rng_buf.* });

    exe.call(args, &results);

    results.fill(.{ &tokens_buf, rng_buf });
    try tokens_buf.toSlice(io, tokens_slice);
    generated_token_slice.items(u32)[0] = tokens_slice.items(u32)[prompt_tokens.len - 1];
}

fn runDecode(allocator: std.mem.Allocator, io: std.Io, platform: *zml.Platform, tokenizer: zml.tokenizer.Tokenizer, exe: zml.Exe, model_buffers: *zml.Bufferized(lfm.Model), rng_buf: *zml.Bufferized(zml.Tensor.Rng), max_seqlen: u32, prompt_tokens: []const u32, generated_token_slice: zml.Slice, config: lfm.Config, writer: *std.Io.Writer) !void {
    var tokenizer_decoder = try tokenizer.decoder();
    defer tokenizer_decoder.deinit();

    var args = try exe.args(allocator);
    defer args.deinit(allocator);

    var results = try exe.results(allocator);
    defer results.deinit(allocator);

    // start with the token generated based on the full prompt.
    var current_token_buffer: zml.Buffer = try .fromSlice(io, platform, generated_token_slice);
    defer current_token_buffer.deinit();

    var timer = try stdx.time.Timer.start();

    // One token has alreadyh been generated by the prefill.
    var num_tokens_generated: usize = 1;

    generation: for (0..max_seqlen + 1) |i| {
        // collect and print generated sequence
        num_tokens_generated += 1;
        const generated_token = generated_token_slice.items(u32)[0];
        if (try tokenizer_decoder.next(generated_token)) |chunk| {
            try writer.writeAll(chunk);
            try writer.flush();
        }

        // check for eos
        if (i == max_seqlen) break :generation;
        if (generated_token == config.eos_token_id) break :generation;

        // current token pos needs to go into a zml.Buffer
        const token_pos_slice: zml.Slice = .init(zml.Shape.init(.{}, .u32), std.mem.sliceAsBytes(&[_]u32{@intCast(prompt_tokens.len + i)}));
        var token_pos_buffer: zml.Buffer = try .fromSlice(io, platform, token_pos_slice);
        defer token_pos_buffer.deinit();

        // call to generate the next token
        args.set(.{ model_buffers, current_token_buffer, token_pos_buffer, rng_buf.* });

        exe.call(args, &results);

        results.fill(.{ &current_token_buffer, rng_buf });

        // extract the generated token from the buffer
        try current_token_buffer.toSlice(io, generated_token_slice);
    }
    const duration = timer.read();
    std.debug.print("\n", .{});
    log.info("✅ Generated {} tokens in {D}: {:.3}tok/s", .{ num_tokens_generated, duration, duration.div(num_tokens_generated).hzFloat() });
}

// Wrapping the prompt as a user message and starting the assistant message
fn tokenizePrompt(allocator: std.mem.Allocator, tokenizer: zml.tokenizer.Tokenizer, config: lfm.Config, prompt: []const u8) ![]u32 {
    var encoder = try tokenizer.encoder();
    defer encoder.deinit();

    const im_start = tokenizer.tokenToId("<|im_start|>") orelse return error.NoSuchToken;
    const im_end = tokenizer.tokenToId("<|im_end|>") orelse return error.NoSuchToken;
    const user = tokenizer.tokenToId("user") orelse return error.NoSuchToken;
    const assistant = tokenizer.tokenToId("assistant") orelse return error.NoSuchToken;
    const newline = (try encoder.encode("\n"))[0];

    var tokens: std.ArrayList(u32) = try .initCapacity(allocator, prompt.len);
    try tokens.appendSlice(allocator, &.{ config.bos_token_id, im_start, user, newline });
    try tokens.appendSlice(allocator, try encoder.encode(prompt));
    try tokens.appendSlice(allocator, &.{ im_end, newline });
    try tokens.appendSlice(allocator, &.{ im_start, assistant, newline });

    return tokens.toOwnedSlice(allocator);
}

fn loadConfig(allocator: std.mem.Allocator, io: std.Io, dir: std.Io.Dir) !std.json.Parsed(lfm.Config) {
    const file = try dir.openFile(io, "config.json", .{});
    defer file.close(io);

    var buffer: [256]u8 = undefined;
    var file_reader = file.reader(io, &buffer);
    var reader: std.json.Reader = .init(allocator, &file_reader.interface);
    defer reader.deinit();

    return try std.json.parseFromTokenSource(lfm.Config, allocator, &reader, .{ .ignore_unknown_fields = true });
}

const InferenceParameters = struct {
    prefill_tokens: zml.Tensor,
    decode_tokens: zml.Tensor,
    token_index: zml.Tensor,
    rng: zml.Tensor.Rng,
};

const InferenceExe = struct {
    prefill: zml.Exe,
    decode: zml.Exe,

    fn deinit(self: InferenceExe) void {
        self.prefill.deinit();
        self.decode.deinit();
    }
};

fn loadTokenizer(allocator: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, progress: *std.Progress.Node) !zml.tokenizer.Tokenizer {
    progress.increaseEstimatedTotalItems(1);
    var node = progress.start("Loading tokenizer...", 1);
    defer node.end();
    var timer = try std.time.Timer.start();
    defer log.info("Loaded tokenizer [{D}]", .{timer.read()});
    const bytes = b: {
        const file = try dir.openFile(io, "tokenizer.json", .{});
        defer file.close(io);
        var reader = file.reader(io, &.{});
        break :b try reader.interface.readAlloc(allocator, try file.length(io));
    };
    defer allocator.free(bytes);

    return try .fromBytes(allocator, io, bytes);
}

fn compilePrefillAndDecode(
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *zml.Platform,
    model: lfm.Model,
    parameters: InferenceParameters,
    progress: *std.Progress.Node,
) !InferenceExe {
    var timer = try std.time.Timer.start();
    defer log.info("Compiled model [{D}]", .{timer.read()});

    // Compile the model twice, one for prefill, one for generation.
    var prefill_fut = try io.concurrent(compile_prefill, .{ allocator, io, platform, model, parameters, progress });
    errdefer if (prefill_fut.cancel(io)) |v| v.deinit() else |_| {};

    var decode_fut = try io.concurrent(compile_decode, .{ allocator, io, platform, model, parameters, progress });
    errdefer if (decode_fut.cancel(io)) |v| v.deinit() else |_| {};

    const prefill_exe = try prefill_fut.await(io);
    const decode_exe = try decode_fut.await(io);

    return .{ .prefill = prefill_exe, .decode = decode_exe };
}

fn compile_prefill(allocator: std.mem.Allocator, io: std.Io, platform: *zml.Platform, model: lfm.Model, parameters: InferenceParameters, progress: *std.Progress.Node) !zml.Exe {
    progress.increaseEstimatedTotalItems(1);
    var node = progress.start("Compiling prefill...", 1);
    defer node.end();
    var timer = try std.time.Timer.start();
    defer log.info("Compiled prefill [{D}]", .{timer.read()});
    return platform.compile(allocator, io, model, .forward, .{
        parameters.prefill_tokens,
        parameters.token_index,
        parameters.rng,
    });
}

fn compile_decode(allocator: std.mem.Allocator, io: std.Io, platform: *zml.Platform, model: lfm.Model, parameters: InferenceParameters, progress: *std.Progress.Node) !zml.Exe {
    progress.increaseEstimatedTotalItems(1);
    var node = progress.start("Compiling decode...", 1);
    defer node.end();
    var timer = try std.time.Timer.start();
    defer log.info("Compiled decode [{D}]", .{timer.read()});
    return platform.compile(allocator, io, model, .forward, .{
        parameters.decode_tokens,
        parameters.token_index,
        parameters.rng,
    });
}
