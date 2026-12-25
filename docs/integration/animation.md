# Playing clips

For an app that plays the example clips or its own: what the animations in the files hold, the timeline of the main USDZ, and the compact files for an app that keeps the clock itself.

The example clips are listed in `clips[]`. Every clip keys every joint, so playing one never depends on what ran before. The sample that plays a clip from its own USDZ is in [the guide](../INTEGRATION.md#animation). Clips of your own: [Poses and clips](poses.md).

## glTF

One animation per clip, named like the clip, 30 fps, linear. A channel has keys only at the frames its values need: the interpolation (slerp for rotations, linear for the root's translation) gives every baked frame back within 0.002° and 0.01 mm, and a joint that stays where it is has one key at time 0. Channels may share samplers and arrays, and keys need not fall on every frame, so read a channel by interpolating, not by taking the n-th key as frame n.

## RealityKit: all clips on one timeline (verified)

The main USDZ holds all clips on one timeline; frame 0 is the rest pose. Slice with the clip's `usdStart` and `usdEnd`. The animation has samples only at the frames where some joint or the root needs one (frames between two samples are interpolated; every frame of a clip is within 0.002° and 0.01 mm of the baked one):

```swift
let timeline = rig.availableAnimations.first { $0.definition is SampledAnimation<JointTransforms> }!
let view = AnimationView(source: timeline.definition, name: clip.name, bindTarget: nil, blendLayer: 0,
                         repeatMode: .none, fillMode: [], trimStart: clip.usdStart, trimEnd: clip.usdEnd,
                         trimDuration: nil, offset: 0, delay: 0, speed: 1)
rig.playAnimation(try AnimationResource.generate(with: view))
```

Two things to know in RealityKit, whichever file you play:

- Play animations on the `Rig` entity. The "global scene animation" that the file's root entity exposes did not move the joints in the offscreen renderer.
- After `stop()`, the pose is released only on the next update; set a rest pose after that, not before.

## Compact clip files

A clip as USDZ plays by itself, but an app that stops it, scrubs it or runs it at another speed sets the time itself, and a clip as data does that without RealityKit's clock. Each example clip ships as `dataFile` (`human-muscle-rig.clip.<clip>.json.deflate`): JSON in the form of `BakedClip` ([Motion files](motion-files.md#in-swift); the same fields as the clip in `clips` of the metadata, with `rotations` per joint that leaves the rest pose, a quaternion for each frame, and `rootTranslation` for each frame), quaternions to 5 decimals and translations to 0.1 mm, compressed with raw DEFLATE (RFC 1951, no header, no checksum). That is what `NSData.decompressed(using: .zlib)` and `COMPRESSION_ZLIB` read; in Python `zlib.decompress(data, -15)`. It holds the baked frames within 0.01° and 0.1 mm and is about a tenth of the USDZ. `pipeline motion` writes the same file beside the USDZ of each clip of your own.

```swift
/// A compact clip file (`dataFile` of a clip): raw DEFLATE (RFC 1951) of JSON in the form of `BakedClip`.
func loadClip(at url: URL) throws -> BakedClip {
    let json = try (Data(contentsOf: url) as NSData).decompressed(using: .zlib) as Data
    return try JSONDecoder().decode(BakedClip.self, from: json)
}

/// The joint transforms of a baked clip at `time` seconds, between two frames by slerp.
func jointTransforms(of clip: BakedClip, at time: Double, joints: [String], rest: [Transform]) -> [Transform] {
    let position = min(max(time, 0), clip.duration) * Double(clip.fps)
    let frame = min(Int(position), clip.frames - 1), next = min(frame + 1, clip.frames - 1)
    let t = Float(position - Double(frame))
    var transforms = rest
    for (i, joint) in joints.enumerated() {
        guard let q = clip.rotations[joint] else { continue }
        let a = simd_quatf(ix: q[frame][0], iy: q[frame][1], iz: q[frame][2], r: q[frame][3])
        let b = simd_quatf(ix: q[next][0], iy: q[next][1], iz: q[next][2], r: q[next][3])
        transforms[i].rotation = simd_slerp(a, b, t)
    }
    let from = SIMD3<Float>(clip.rootTranslation[frame]), to = SIMD3<Float>(clip.rootTranslation[next])
    transforms[0].translation += from + (to - from) * t
    return transforms
}
```

Playing it, with `meta` the metadata decoded by your own types, `info` the clip's entry in its `clips`, `folder` the folder that holds the release, `rig` the figure's `ModelEntity` and `clock` the time the app has reached in seconds:

```swift
let restTransforms = rig.jointTransforms                          // before anything played
let joints = meta.joints.map(\.name)                              // in the order of rig.jointNames
let clip = try loadClip(at: folder.appending(path: info.dataFile))

// on every update, with the clock the app keeps: it sets it to play, pause or scrub (wrap it by clip.duration for a loop)
rig.jointTransforms = jointTransforms(of: clip, at: clock, joints: joints, rest: restTransforms)
```

The RealityKit check compiles and runs this code on every build.
