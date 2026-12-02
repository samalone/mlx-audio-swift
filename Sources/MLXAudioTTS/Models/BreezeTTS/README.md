# Breeze TTS 2

Breeze TTS 2 is a bilingual English and Chinese text-to-speech model with natural-language voice design and zero-shot voice cloning.

## Load a model

The same Swift code works with the BF16, 8-bit, and 4-bit MLX checkpoints:

- `mlx-community/Breeze-TTS-2-mlx`
- `mlx-community/Breeze-TTS-2-mlx-8bit`
- `mlx-community/Breeze-TTS-2-mlx-4bit`

```swift
import MLXAudioCore
import MLXAudioTTS

let model = try await TTS.loadModel(
    modelRepo: "mlx-community/Breeze-TTS-2-mlx-4bit"
)

let audio = try await model.generate(
    text: "Hello from Breeze TTS 2.",
    voice: "A clear and calm English narrator",
    refAudio: nil,
    refText: nil,
    language: "English"
)
```

`voice` is the voice-design instruction. The generic `language` field does not change Breeze prompt assembly; include language, accent, pace, tone, and style in the instruction when needed.

## Voice cloning

Pass one reference waveform and its exact transcript:

```swift
let cloned = try await model.generate(
    text: "This sentence uses the reference voice.",
    voice: nil,
    refAudio: referenceAudio.materialized(),
    refText: "The exact words spoken in the reference clip.",
    language: "English"
)
```

You can also set `voice` while cloning to direct the cloned voice. The model uses classifier-free guidance for voice design and directed cloning.

Set `model.cfgScale` to change the guidance scale (default 4). A scale of 1 turns guidance off: the model then skips the unconditional backbone and depth-decoder passes it otherwise runs alongside the conditional ones.

## Sampling parameters

Breeze reads `maxTokens` (the frame limit), `temperature`, `topP`, `topK`, `minP`, `seed` and `repetitionPenalty` from `GenerateParameters`. The default penalty is 1, which turns it off.

**Breeze ignores `repetitionContextSize`.** As in the Python reference, the repetition penalty applies to the first-codebook token of every frame generated so far in the utterance, not to a window of the last N. Each distinct token is penalized once, however often it occurs; the prompt and the other codebooks, which the depth decoder samples, are not penalized. Changing `repetitionContextSize` does not change Breeze's output.

## Output and streaming

Breeze returns mono audio at 24 kHz. `generateStream` reports token and timing events while it generates, then yields the decoded waveform as one audio event. `generateStream(..., streamingInterval:)`, which `generateSamplesStream` uses, instead yields an audio event for every `streamingInterval` seconds of audio as soon as it is generated, like the Python reference's `stream=True`; a last audio event holds the rest, if any, and the info event comes after all the audio. See [Streaming decode](#streaming-decode).

## Step-wise generation

To control when each frame is generated, for example to interleave several generations on one GPU, make a generator from a `BreezeTTSModel` and step it yourself. Each `step()` produces one codec frame (one token per codebook) and returns `nil` once the speech has ended:

```swift
let generator = try breeze.makeGenerator(
    text: "This sentence uses the reference voice.",
    refAudio: referenceAudio,
    refText: "The exact words spoken in the reference clip.",
    parameters: GenerateParameters(maxTokens: 750, temperature: 0.9, topK: 50, seed: 42)
)
while let frame = generator.step() {
    // frame holds this frame's codes; generator.frames holds them all.
}
let audio = try breeze.decode(frames: generator.frames)
```

`generator.finishReason` then says whether the model ended the speech (`.endOfSpeech`) or the generator reached `maxTokens` (`.maxFrames`). A finished generator drops its KV caches and hidden states but keeps `frames`. Without a `seed` the output is not reproducible.

Each generator has its own KV caches and its own sampler, and a seeded sampler keeps its own random state, so generators stepped alternately produce the same codes as when each runs alone. `generate` and `generateStream` are built on the same generator.

### Reusing a cloned voice

Every prompt for a cloned voice starts with the same prefix: the reference transcript, the reference clip's codec codes, and an end-of-speech frame. The target text, with any instruction, comes after it. To speak many lines in one voice, prepare the reference once. That encodes the clip and prefills the backbone with the prefix, so each generator then prefills only its own text:

```swift
let voice = try breeze.preparePrompt(
    refAudio: referenceAudio,
    refText: "The exact words spoken in the reference clip."
)
let generator = try breeze.makeGenerator(
    text: "This sentence uses the reference voice.",
    instruction: "A warm, slow voice",   // optional, per generation
    prepared: voice,
    parameters: GenerateParameters(maxTokens: 750, temperature: 0.9, topK: 50, seed: 42)
)
```

With the same seed, this produces exactly the codes that passing `refAudio` and `refText` to `makeGenerator` produces, because that prepares the prompt the same way on every call. (The backbone is always prefilled in two passes, the prefix and then the text. In bfloat16 that rounds differently from the Python reference's single pass, so seeded output differs from the reference's.) The instruction is not part of the prepared prompt: the text encoder reads the instruction and the target text together, in both directions, so they are encoded together for each generation.

A prepared prompt is immutable, so any number of generators can be made from one and stepped in any interleaving. Like the model, use it only on the thread that runs MLX work; it may be released from any thread. It saves compute, not memory per generator: a generator keeps no reference to it, but copies the prefix's keys and values into caches of its own (rounded up to a multiple of 256 positions, and twice when it uses guidance). The prepared prompt holds its own copy of the prefix's keys and values, about 115 KB per position on the 8-bit checkpoint (`byteCount` reports the size), until the last reference to it goes away.

## Streaming decode

To play audio while a generator is still stepping, decode its frames with a `BreezeStreamingDecoder`:

```swift
let decoder = try breeze.makeStreamingDecoder()
while let frame = generator.step() {
    let samples = try decoder.append(frames: [frame])
    // Play samples now: no later frame changes them.
}
let tail = try decoder.finish()
```

The codec decoder is causal, so the streaming decoder carries each layer's left context from one call to the next and decodes only the new frames. It decodes in fixed groups of `chunkFrames` frames (default 4; each frame is 1,920 samples, 80 ms): `append` returns the samples of every complete group, and `finish` decodes the rest and releases the decoder's state. The output for a frame list does not depend on how the frames are split across `append` calls. Smaller groups give audio sooner and cost more: in a release build on an M1 Max, decoding in groups of 1, 4 and 25 frames took about 4, 2 and 1 times as long as decoding the whole utterance at once, which is itself about 6% of generation time.

Each streaming decoder owns its state, so several can share one model and be used in any interleaving. The streamed audio matches `decode(frames:)` up to floating-point rounding, not bit for bit, for up to 300 frames (24 seconds). Past 300 frames `decode(frames:)` restarts the codec every 300 frames with 25 frames of left context, a memory bound inherited from upstream, so the two differ there. Streaming keeps the codec's full causal context with bounded memory (the codec's attention window is 72 frames), so for long utterances the streamed audio is the reference output.

`append` throws unless every frame has one code per codebook, each in `0 ..< 2048` (the codec's codebook size). Frames from a generator always are.

## License

The Swift source in this repository uses the repository license. Breeze model weights, derived checkpoints, and self-hosted output use the Breeze model license, which limits use to research and non-commercial work. Review the [Breeze TTS 2 model card](https://huggingface.co/BreezeBlue/Breeze-TTS-2) before downloading or using a checkpoint.
