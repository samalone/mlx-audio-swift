@preconcurrency import MLX
@preconcurrency import MLXAudioCore
import MLXNN
import Foundation

final class BreezeAudioEmbedding: Module {
    let numCodebooks: Int
    let vocabSize: Int

    @ModuleInfo(key: "embed_audio_tokens") var embedAudioTokens: Embedding
    @ModuleInfo(key: "audio_embeds_projector") var audioEmbedsProjector: Linear?

    init(numCodebooks: Int, vocabSize: Int, audioEmbedSize: Int, hiddenSize: Int) {
        self.numCodebooks = numCodebooks
        self.vocabSize = vocabSize
        _embedAudioTokens.wrappedValue = Embedding(
            embeddingCount: numCodebooks * vocabSize,
            dimensions: audioEmbedSize
        )
        _audioEmbedsProjector.wrappedValue = audioEmbedSize == hiddenSize
            ? nil
            : Linear(audioEmbedSize, hiddenSize, bias: false)
    }

    func callAsFunction(_ codebooks: MLXArray) -> MLXArray {
        precondition(
            codebooks.ndim == 3 && codebooks.dim(-1) == numCodebooks,
            "Breeze audio codebooks must have shape [batch, time, numCodebooks]"
        )
        let offsets = MLX.arange(numCodebooks).reshaped([1, 1, numCodebooks]) * vocabSize
        var hidden = embedAudioTokens(codebooks + offsets)
        if let audioEmbedsProjector {
            hidden = audioEmbedsProjector(hidden)
        }
        return hidden.sum(axis: -2)
    }
}

final class BreezeBackbone: Module {
    @ModuleInfo(key: "embed_tokens") var embedTokens: BreezeAudioEmbedding
    @ModuleInfo var layers: [Qwen3TransformerBlock]
    @ModuleInfo var norm: RMSNorm

    init(config: BreezeTTSConfig) {
        let backbone = config.backboneConfig
        let qwen = Qwen3Configuration(
            hiddenSize: backbone.hiddenSize,
            hiddenLayers: backbone.numHiddenLayers,
            intermediateSize: backbone.intermediateSize,
            attentionHeads: backbone.numAttentionHeads,
            kvHeads: backbone.numKeyValueHeads,
            headDim: backbone.headDim,
            vocabularySize: backbone.vocabSize,
            rmsNormEps: backbone.rmsNormEps,
            ropeTheta: backbone.ropeTheta,
            ropeScaling: backbone.ropeScaling,
            maxPositionEmbeddings: backbone.maxPositionEmbeddings
        )
        _embedTokens.wrappedValue = BreezeAudioEmbedding(
            numCodebooks: config.numCodebooks,
            vocabSize: config.audioVocabSize,
            audioEmbedSize: config.audioEmbedSize,
            hiddenSize: backbone.hiddenSize
        )
        _layers.wrappedValue = (0..<backbone.numHiddenLayers).map { _ in Qwen3TransformerBlock(qwen) }
        _norm.wrappedValue = RMSNorm(dimensions: backbone.hiddenSize, eps: backbone.rmsNormEps)
    }

    func callAsFunction(
        inputIDs: MLXArray? = nil,
        inputEmbeddings: MLXArray? = nil,
        cache: [KVCache]? = nil
    ) -> MLXArray {
        precondition((inputIDs == nil) != (inputEmbeddings == nil), "Pass input IDs or embeddings")
        var hidden = inputEmbeddings ?? embedTokens(inputIDs!)
        let mask = createAttentionMask(h: hidden, cache: cache?.first)
        for (index, layer) in layers.enumerated() {
            hidden = layer(hidden, mask: mask, cache: cache?[index])
        }
        return norm(hidden)
    }

    func makeCache() -> [KVCache] {
        layers.map { _ in KVCacheSimple() }
    }
}

final class BreezeDepthAttention: Module {
    let config: BreezeDepthDecoderConfig
    let scale: Float
    let rope: RoPE

    @ModuleInfo(key: "q_proj") var query: Linear
    @ModuleInfo(key: "k_proj") var key: Linear
    @ModuleInfo(key: "v_proj") var value: Linear
    @ModuleInfo(key: "o_proj") var output: Linear

    init(config: BreezeDepthDecoderConfig) {
        self.config = config
        self.scale = Foundation.pow(Float(config.headDim), -0.5)
        self.rope = RoPE(dimensions: config.headDim, traditional: false, base: config.ropeTheta, scale: 1)
        _query.wrappedValue = Linear(config.hiddenSize, config.numAttentionHeads * config.headDim, bias: false)
        _key.wrappedValue = Linear(config.hiddenSize, config.numKeyValueHeads * config.headDim, bias: false)
        _value.wrappedValue = Linear(config.hiddenSize, config.numKeyValueHeads * config.headDim, bias: false)
        _output.wrappedValue = Linear(config.numAttentionHeads * config.headDim, config.hiddenSize, bias: false)
    }

    func callAsFunction(_ x: MLXArray, cache: KVCache? = nil) -> MLXArray {
        let batch = x.dim(0)
        let length = x.dim(1)
        let offset = cache?.offset ?? 0
        let queries = rope(
            query(x).reshaped([batch, length, config.numAttentionHeads, config.headDim])
                .transposed(0, 2, 1, 3),
            offset: offset
        )
        let keys = rope(
            key(x).reshaped([batch, length, config.numKeyValueHeads, config.headDim])
                .transposed(0, 2, 1, 3),
            offset: offset
        )
        let values = value(x)
            .reshaped([batch, length, config.numKeyValueHeads, config.headDim])
            .transposed(0, 2, 1, 3)
        let attended = attentionWithCacheUpdate(
            queries: queries,
            keys: keys,
            values: values,
            cache: cache,
            scale: scale,
            mask: length > 1 ? .causal : .none
        )
        return output(attended.transposed(0, 2, 1, 3).reshaped([batch, length, -1]))
    }

    /// One position at `previous`'s length, as `callAsFunction` computes it
    /// with a cache holding `previous`, returning the extended keys and values
    /// in place of updating a cache. `fusedProjection`, if given, computes the
    /// query, key and value projections side by side.
    func step(
        _ x: MLXArray,
        previous: (keys: MLXArray, values: MLXArray)?,
        fusedProjection: QuantizedLinear?
    ) -> (output: MLXArray, keys: MLXArray, values: MLXArray) {
        let offset = previous?.keys.dim(2) ?? 0
        let q, k, v: MLXArray
        if let fusedProjection {
            let projected = fusedProjection(x)
            let queryWidth = config.numAttentionHeads * config.headDim
            let keyWidth = config.numKeyValueHeads * config.headDim
            q = projected[.ellipsis, ..<queryWidth]
            k = projected[.ellipsis, queryWidth ..< (queryWidth + keyWidth)]
            v = projected[.ellipsis, (queryWidth + keyWidth)...]
        } else {
            (q, k, v) = (query(x), key(x), value(x))
        }
        let queries = rope(
            q.reshaped([1, 1, config.numAttentionHeads, config.headDim]).transposed(0, 2, 1, 3),
            offset: offset
        )
        var keys = rope(
            k.reshaped([1, 1, config.numKeyValueHeads, config.headDim]).transposed(0, 2, 1, 3),
            offset: offset
        )
        var values = v
            .reshaped([1, 1, config.numKeyValueHeads, config.headDim])
            .transposed(0, 2, 1, 3)
        if let previous {
            keys = concatenated([previous.keys, keys], axis: 2)
            values = concatenated([previous.values, values], axis: 2)
        }
        let attended = MLXFast.scaledDotProductAttention(
            queries: queries, keys: keys, values: values, scale: scale, mask: .none
        )
        return (output(attended.transposed(0, 2, 1, 3).reshaped([1, 1, -1])), keys, values)
    }
}

final class BreezeDepthMLP: Module {
    @ModuleInfo(key: "gate_proj") var gate: Linear
    @ModuleInfo(key: "down_proj") var down: Linear
    @ModuleInfo(key: "up_proj") var up: Linear

    init(config: BreezeDepthDecoderConfig) {
        _gate.wrappedValue = Linear(config.hiddenSize, config.intermediateSize, bias: false)
        _down.wrappedValue = Linear(config.intermediateSize, config.hiddenSize, bias: false)
        _up.wrappedValue = Linear(config.hiddenSize, config.intermediateSize, bias: false)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        down(silu(gate(x)) * up(x))
    }
}

final class BreezeDepthLayer: Module {
    @ModuleInfo(key: "self_attn") var attention: BreezeDepthAttention
    @ModuleInfo var mlp: BreezeDepthMLP
    @ModuleInfo(key: "input_layernorm") var inputNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionNorm: RMSNorm

    init(config: BreezeDepthDecoderConfig) {
        _attention.wrappedValue = BreezeDepthAttention(config: config)
        _mlp.wrappedValue = BreezeDepthMLP(config: config)
        _inputNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        _postAttentionNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
    }

    func callAsFunction(_ x: MLXArray, cache: KVCache? = nil) -> MLXArray {
        let attended = x + attention(inputNorm(x), cache: cache)
        return attended + mlp(postAttentionNorm(attended))
    }

    func step(
        _ x: MLXArray,
        previous: (keys: MLXArray, values: MLXArray)?,
        fusedProjection: QuantizedLinear?
    ) -> (output: MLXArray, keys: MLXArray, values: MLXArray) {
        let (attention, keys, values) = attention.step(
            inputNorm(x), previous: previous, fusedProjection: fusedProjection)
        let attended = x + attention
        return (attended + mlp(postAttentionNorm(attended)), keys, values)
    }
}

final class BreezeDepthModel: Module {
    let config: BreezeDepthDecoderConfig
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    @ModuleInfo(key: "backbone_hidden_state_projector") var backboneProjector: Linear?
    @ModuleInfo(key: "inputs_embeds_projector") var inputProjector: Linear
    @ModuleInfo var layers: [BreezeDepthLayer]
    @ModuleInfo var norm: RMSNorm

    init(config: BreezeDepthDecoderConfig) {
        self.config = config
        _embedTokens.wrappedValue = Embedding(
            embeddingCount: config.numCodebooks * config.vocabSize,
            dimensions: config.audioEmbedSize
        )
        _backboneProjector.wrappedValue = config.backboneHiddenSize == config.audioEmbedSize
            ? nil
            : Linear(config.backboneHiddenSize, config.audioEmbedSize, bias: false)
        _inputProjector.wrappedValue = Linear(config.audioEmbedSize, config.hiddenSize, bias: false)
        _layers.wrappedValue = (0..<config.numHiddenLayers).map { _ in BreezeDepthLayer(config: config) }
        _norm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
    }

    func callAsFunction(_ tokenIDs: MLXArray, backboneHiddenState: MLXArray) -> MLXArray {
        precondition(tokenIDs.ndim == 2, "Depth token IDs must have shape [batch, time]")
        precondition(backboneHiddenState.ndim == 2, "Backbone hidden state must have shape [batch, hidden]")
        precondition(tokenIDs.dim(0) == backboneHiddenState.dim(0), "Depth batch sizes must match")
        let length = tokenIDs.dim(1)
        let positions = MLX.maximum(MLX.arange(length) - 1, MLXArray(0))
        var embeddings = embedTokens(tokenIDs + positions.reshaped([1, length]) * config.vocabSize)
        var backbone = backboneHiddenState
        if let backboneProjector {
            backbone = backboneProjector(backbone)
        }
        embeddings = concatenated([
            backbone.expandedDimensions(axis: 1),
            embeddings[0..., 1..., 0...],
        ], axis: 1)
        var hidden = inputProjector(embeddings)
        for layer in layers {
            hidden = layer(hidden)
        }
        return norm(hidden)
    }

    /// A fresh KV cache for one frame of depth decoding.
    func makeCache() -> [KVCache] {
        layers.map { _ in KVCacheSimple() }
    }

    /// Runs one position through the stack, extending `cache` in place.
    func step(_ embeddings: MLXArray, cache: [KVCache]) -> MLXArray {
        var hidden = inputProjector(embeddings)
        for (layer, layerCache) in zip(layers, cache) {
            hidden = layer(hidden, cache: layerCache)
        }
        return norm(hidden)
    }

    /// `step` without a cache object: `previous` holds each layer's keys and
    /// values so far (empty for the first position), and the result holds
    /// them extended by this position. `fusedProjections` holds each layer's
    /// fused query, key and value projection, or `nil` to use the separate ones.
    func step(
        _ embeddings: MLXArray,
        previous: [(keys: MLXArray, values: MLXArray)],
        fusedProjections: [QuantizedLinear?]
    ) -> (hidden: MLXArray, layers: [(keys: MLXArray, values: MLXArray)]) {
        var hidden = inputProjector(embeddings)
        var layerStates = [(keys: MLXArray, values: MLXArray)]()
        for (index, layer) in layers.enumerated() {
            let (output, keys, values) = layer.step(
                hidden,
                previous: previous.isEmpty ? nil : previous[index],
                fusedProjection: fusedProjections[index]
            )
            hidden = output
            layerStates.append((keys, values))
        }
        return (norm(hidden), layerStates)
    }
}

final class BreezeCodebooksHead: Module {
    @ParameterInfo var weight: MLXArray

    init(headCount: Int, hiddenSize: Int, vocabSize: Int) {
        _weight.wrappedValue = MLXArray.zeros([headCount, hiddenSize, vocabSize])
    }
}

final class BreezeDepthDecoder: Module {
    @ModuleInfo var model: BreezeDepthModel
    @ModuleInfo(key: "codebooks_head") var codebooksHead: BreezeCodebooksHead

    init(config: BreezeDepthDecoderConfig) {
        _model.wrappedValue = BreezeDepthModel(config: config)
        _codebooksHead.wrappedValue = BreezeCodebooksHead(
            headCount: config.numCodebooks - 1,
            hiddenSize: config.hiddenSize,
            vocabSize: config.vocabSize
        )
    }

    func nextLogits(tokenIDs: MLXArray, backboneHiddenState: MLXArray) -> MLXArray {
        let headIndex = tokenIDs.dim(1) - 2
        precondition(headIndex >= 0 && headIndex < codebooksHead.weight.dim(0), "Invalid depth head")
        let hidden = model(tokenIDs, backboneHiddenState: backboneHiddenState)[0..., -1, 0...]
        return matmul(hidden, codebooksHead.weight[headIndex])
    }

    /// Seeds a frame's cache with position zero: the backbone hidden state.
    func startFrame(backboneHiddenState: MLXArray, cache: [KVCache]) {
        var state = backboneHiddenState
        if let projector = model.backboneProjector {
            state = projector(state)
        }
        _ = model.step(state.expandedDimensions(axis: 1), cache: cache)
    }

    /// Predicts codebook `headIndex + 1` from the token at `headIndex`,
    /// extending `cache` by one position.
    func stepLogits(cache: [KVCache], headIndex: Int, tokenID: MLXArray) -> MLXArray {
        precondition(headIndex >= 0 && headIndex < codebooksHead.weight.dim(0), "Invalid depth head")
        let ids = tokenID.asType(.int32).reshaped([1, 1]) + Int32(headIndex * model.config.vocabSize)
        let hidden = model.step(model.embedTokens(ids), cache: cache)[0..., -1, 0...]
        return matmul(hidden, codebooksHead.weight[headIndex])
    }

    /// Each layer's keys and values for one frame of depth decoding, flat:
    /// `[keys0, values0, keys1, values1, ...]`.
    typealias FrameState = [MLXArray]

    /// Made on first use, after the weights are loaded; see
    /// ``BreezeCompiledDepthSteps``.
    private lazy var compiled = BreezeCompiledDepthSteps(decoder: self)

    /// `startFrame`, compiled, returning the frame's state in place of filling
    /// a cache. Gives the same keys and values bit for bit.
    func startFrame(backboneHiddenState: MLXArray) -> FrameState {
        // The compiled step is traced for batch 1 (it reshapes to [1, 1, …]).
        precondition(backboneHiddenState.dim(0) == 1, "compiled depth steps take batch 1")
        return compiled.start([backboneHiddenState])
    }

    /// `stepLogits`, compiled, extending `state` in place of a cache. Gives
    /// the same logits bit for bit. The head is the state's length minus one.
    func stepLogits(state: inout FrameState, tokenID: MLXArray) -> MLXArray {
        precondition(state[0].dim(2) <= codebooksHead.weight.dim(0), "Invalid depth head")
        let output = compiled.step([tokenID.asType(.int32)] + state)
        state = Array(output.dropFirst())
        return output[0]
    }
}

/// The depth decoder's per-position step as compiled MLX graphs
/// (lark-vm9.12).
///
/// A frame runs fifteen small steps through twelve layers, a few thousand
/// kernels whose time is mostly the quantized matmuls reading weights.
/// Compiling the step lets MLX replay the graph without rebuilding it and
/// fuse its elementwise operations, and fusing each layer's query, key and
/// value projections into one quantized matmul saves two kernels per layer:
/// together about 7% of the depth decoder's time on an M1 Max. Both keep every result bit-identical: a fused kernel rounds each
/// operation to its own type, as separate kernels do, and a quantized matmul
/// computes each output row on its own, so concatenating weights by row
/// changes nothing. The real-model tests' recorded codes check this.
///
/// The step takes and returns each layer's keys and values rather than
/// updating a cache. MLX traces it once for each cached length, so the
/// position and head, which follow from that length, are constants of each
/// trace. Each thread keeps its own traces.
///
/// The graphs hold the decoder's weights as they are when this is made, and
/// the fused projections hold a copy of the query, key and value weights
/// (19 MB for the 8-bit checkpoint, 6% of the depth decoder). This is not a
/// `Module`, so neither is part of the decoder's parameters.
final class BreezeCompiledDepthSteps {
    /// `[backboneHiddenState]` to `[keys0, values0, keys1, ...]` at position zero.
    let start: ([MLXArray]) -> [MLXArray]
    /// `[token, keys0, values0, ...]` to `[logits, keys0, values0, ...]`, one position longer.
    let step: ([MLXArray]) -> [MLXArray]

    init(decoder: BreezeDepthDecoder) {
        let model = decoder.model
        let headWeights = decoder.codebooksHead.weight
        let fused = model.layers.map {
            Self.fuse([$0.attention.query, $0.attention.key, $0.attention.value])
        }
        eval(fused.compactMap { $0 }.flatMap { [$0.weight, $0.scales] })
        start = compile(inputs: [], outputs: [], shapeless: false) { inputs in
            var state = inputs[0]
            if let projector = model.backboneProjector {
                state = projector(state)
            }
            return model.step(state.expandedDimensions(axis: 1), previous: [], fusedProjections: fused)
                .layers.flatMap { [$0.keys, $0.values] }
        }
        step = compile(inputs: [], outputs: [], shapeless: false) { inputs in
            let previous = stride(from: 1, to: inputs.count, by: 2).map { (keys: inputs[$0], values: inputs[$0 + 1]) }
            let headIndex = previous[0].keys.dim(2) - 1
            let ids = inputs[0].reshaped([1, 1]) + Int32(headIndex * model.config.vocabSize)
            let (hidden, layers) = model.step(model.embedTokens(ids), previous: previous, fusedProjections: fused)
            let logits = matmul(hidden[0..., -1, 0...], headWeights[headIndex])
            return [logits] + layers.flatMap { [$0.keys, $0.values] }
        }
    }

    /// One quantized layer computing `linears` side by side, or `nil` unless
    /// all are quantized alike without biases.
    static func fuse(_ linears: [Linear]) -> QuantizedLinear? {
        let quantized = linears.compactMap { $0 as? QuantizedLinear }
        guard quantized.count == linears.count, let first = quantized.first,
              quantized.allSatisfy({
                  $0.bias == nil && $0.biases == nil && $0.globalScale == nil
                      && $0.groupSize == first.groupSize && $0.bits == first.bits && $0.mode == first.mode
              })
        else { return nil }
        return QuantizedLinear(
            weight: concatenated(quantized.map(\.weight), axis: 0),
            scales: concatenated(quantized.map(\.scales), axis: 0),
            biases: nil,
            groupSize: first.groupSize,
            bits: first.bits,
            mode: first.mode
        )
    }
}
