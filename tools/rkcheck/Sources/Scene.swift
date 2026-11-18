// Offscreen RealityKit scene: loaded USDZ, camera, lights, animation slicing, PNG output.
import CoreGraphics
import Foundation
import ImageIO
import Metal
import RealityKit
import simd
import UniformTypeIdentifiers

struct RKError: Error, CustomStringConvertible {
    let description: String
    init(_ description: String) { self.description = description }
}

@MainActor final class FigureScene {
    static let background: [UInt8] = [242, 242, 244]

    let meta: Metadata
    let root: Entity
    let rig: ModelEntity
    let restTransforms: [Transform]
    let width: Int, height: Int
    private let renderer: RealityRenderer
    private let target: MTLTexture
    private let camera = Entity()
    private let keyLight = DirectionalLight()
    private let timeline: AnimationResource?
    private var clips: [String: AnimationResource] = [:]
    private var controller: AnimationPlaybackController?
    /// Second instance of the rig (same mesh) for the x-ray veil.
    private var veil: ModelEntity?
    /// The equipment of every setup, loaded from its own file and hidden until a shot shows it.
    private(set) var setups: [String: Entity] = [:]

    init(usdz: String, meta: Metadata, size: [Int]) throws {
        self.meta = meta
        width = size[0]; height = size[1]
        root = try Entity.load(contentsOf: URL(fileURLWithPath: usdz))
        let models = Self.collect(root).compactMap { $0 as? ModelEntity }.filter { $0.model != nil }
        guard let rig = models.first else { throw RKError("no ModelEntity in \(usdz)") }
        self.rig = rig
        restTransforms = rig.jointTransforms
        timeline = Self.timeline(of: rig)

        let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba8Unorm_srgb, width: width, height: height, mipmapped: false)
        desc.usage = [.renderTarget, .shaderRead]
        desc.storageMode = .shared
        guard let device = MTLCreateSystemDefaultDevice(), let tex = device.makeTexture(descriptor: desc) else {
            throw RKError("no Metal device")
        }
        target = tex
        renderer = try RealityRenderer()
        try setUpLighting()
        renderer.entities.append(root)
        let directory = (usdz as NSString).deletingLastPathComponent
        for (name, setup) in meta.setups {
            let entity = try Entity.load(contentsOf: URL(fileURLWithPath: directory + "/" + setup.files.usdz))
            entity.isEnabled = false
            renderer.entities.append(entity)
            setups[name] = entity
        }
        renderer.entities.append(camera)
        renderer.entities.append(keyLight)
        renderer.activeCamera = camera
        renderer.cameraSettings.colorBackground = .color(CGColor(
            red: CGFloat(Self.background[0]) / 255, green: CGFloat(Self.background[1]) / 255, blue: CGFloat(Self.background[2]) / 255, alpha: 1))
        renderer.cameraSettings.isToneMappingEnabled = false
    }

    /// The skeletal timeline: the rig also lists "scene"/"subtree" group wrappers around it.
    static func timeline(of rig: ModelEntity) -> AnimationResource? {
        rig.availableAnimations.first { $0.definition is SampledAnimation<JointTransforms> }
    }

    static func collect(_ e: Entity) -> [Entity] { [e] + e.children.flatMap(collect) }

    // MARK: lighting

    /// Soft sky/ground gradient as image-based light so no side of the figure is black.
    private func setUpLighting() throws {
        let w = 128, h = 64
        var px = [UInt8](repeating: 255, count: w * h * 4)
        for y in 0..<h {
            let t = Double(y) / Double(h - 1)  // 0 = zenith, 1 = nadir
            let v = UInt8((235 - 105 * t).rounded())
            for x in 0..<w { for c in 0..<3 { px[(y * w + x) * 4 + c] = v } }
        }
        let ctx = CGContext(data: &px, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
                            space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
        let env = try EnvironmentResource(equirectangular: ctx.makeImage()!, options: .init())
        renderer.lighting.resource = env
        keyLight.light.intensity = 1000
    }

    // MARK: camera

    /// Orthographic camera whose vertical extent is `frame.height`; key light sits upper-left of the camera.
    func placeCamera(_ shot: Shots.Shot) {
        let az = Float(shot.view.azimuth) * .pi / 180, el = Float(shot.view.elevation) * .pi / 180
        let center = SIMD3<Float>(shot.frame.center)
        let dir = SIMD3<Float>(sin(az) * cos(el), sin(el), cos(az) * cos(el))
        var ortho = OrthographicCameraComponent()
        ortho.scale = shot.frame.height / 2
        ortho.scaleDirection = .vertical
        ortho.near = 0.05
        ortho.far = 20
        camera.components.set(ortho)
        camera.look(at: center, from: center + 4 * dir, relativeTo: nil)

        let forward = -dir
        let right = normalize(cross(forward, [0, 1, 0]))
        let up = cross(right, forward)
        keyLight.look(at: center, from: center + 3 * dir + 2 * up - 2 * right, relativeTo: nil)
    }

    // MARK: pose

    /// Leaves the rig at `time` seconds into `clip`, or in the rest pose when `clip` is nil.
    func pose(clip: Metadata.Clip?, time: Double) throws {
        if let running = controller {
            running.stop()
            controller = nil
            try renderer.update(0)  // the stop is only applied on the next tick; resetting before it gets overwritten
        }
        rig.jointTransforms = restTransforms
        guard let clip else { return }
        try play(try slice(clip), time: time)
    }

    /// Leaves the rig in a static pose of the metadata, set directly on the joints.
    func pose(named name: String) throws {
        guard let target = meta.poses[name] else { throw RKError("unknown pose \(name)") }
        try pose(clip: nil, time: 0)
        var transforms = restTransforms
        for (j, joint) in meta.joints.enumerated() {
            if let r = target.rotations[joint.name] { transforms[j].rotation = simd_quatf(ix: r[0], iy: r[1], iz: r[2], r: r[3]) }
        }
        transforms[0].translation += SIMD3<Float>(target.rootTranslation)
        rig.jointTransforms = transforms
    }

    /// Plays any animation resource on the rig and advances it to `time`.
    func play(_ resource: AnimationResource, time: Double) throws {
        if let running = controller {
            running.stop()
            try renderer.update(0)
            rig.jointTransforms = restTransforms
        }
        controller = rig.playAnimation(resource, transitionDuration: 0, startsPaused: false)
        try renderer.update(0)  // first tick only starts the clock
        try renderFrame(deltaTime: time)
    }

    private func slice(_ clip: Metadata.Clip) throws -> AnimationResource {
        if let cached = clips[clip.name] { return cached }
        guard let timeline else { throw RKError("rig has no animation") }
        let view = AnimationView(source: timeline.definition, name: clip.name, bindTarget: nil, blendLayer: 0,
                                 repeatMode: .none, fillMode: [], trimStart: clip.usdStart, trimEnd: clip.usdEnd,
                                 trimDuration: nil, offset: 0, delay: 0, speed: 1)
        let resource = try AnimationResource.generate(with: view)
        clips[clip.name] = resource
        return resource
    }

    /// Shows the props of one setup, or none when `name` is nil.
    func showSetup(_ name: String?) {
        for (id, entity) in setups { entity.isEnabled = id == name }
    }

    // MARK: veil

    /// Shows the veil with these materials, or hides it when nil.
    func setVeil(_ materials: [any Material]?) {
        guard let materials else { veil?.isEnabled = false; return }
        if veil == nil {
            let copy = rig.clone(recursive: false)
            rig.parent?.addChild(copy)
            veil = copy
        }
        veil?.model?.materials = materials
        veil?.isEnabled = true
    }

    // MARK: render

    private func renderFrame(deltaTime: TimeInterval) throws {
        let done = DispatchSemaphore(value: 0)
        let output = try RealityRenderer.CameraOutput(.singleProjection(colorTexture: target))
        try renderer.updateAndRender(deltaTime: deltaTime, cameraOutput: output, onComplete: { _ in done.signal() })
        guard done.wait(timeout: .now() + 30) == .success else { throw RKError("render timeout") }
    }

    /// Renders the current state; returns RGBA8 pixels (sRGB).
    func renderPixels() throws -> [UInt8] {
        if let veil, veil.isEnabled { veil.jointTransforms = rig.jointTransforms }  // the veil follows the pose
        try renderFrame(deltaTime: 0)
        var bytes = [UInt8](repeating: 0, count: width * height * 4)
        target.getBytes(&bytes, bytesPerRow: width * 4, from: MTLRegionMake2D(0, 0, width, height), mipmapLevel: 0)
        return bytes
    }

    func writePNG(_ bytes: [UInt8], to path: String) throws {
        var bytes = bytes
        let ctx = CGContext(data: &bytes, width: width, height: height, bitsPerComponent: 8, bytesPerRow: width * 4,
                            space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
        guard let dest = CGImageDestinationCreateWithURL(URL(fileURLWithPath: path) as CFURL, UTType.png.identifier as CFString, 1, nil) else {
            throw RKError("cannot write \(path)")
        }
        CGImageDestinationAddImage(dest, ctx.makeImage()!, nil)
        CGImageDestinationFinalize(dest)
    }
}
