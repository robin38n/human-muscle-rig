// Spike: load a USDZ with RealityKit on macOS without a window, report its structure,
// pose it, play and slice its animation, rewrite the palette texture, and render offscreen.
//
//   xcrun swiftc -swift-version 5 -parse-as-library -O rkcheck.swift -o rkcheck
//   ./rkcheck out/test.usdz out/

import CoreGraphics
import Foundation
import ImageIO
import Metal
import RealityKit
import UniformTypeIdentifiers

@main struct RKCheck {
    static let width = 512, height = 768

    @MainActor static func main() throws {
        let args = CommandLine.arguments
        guard args.count >= 2 else { print("usage: rkcheck file.usdz [outdir]"); exit(64) }
        let outDir = args.count > 2 ? args[2] : "."
        let root = try Entity.load(contentsOf: URL(fileURLWithPath: args[1]))

        print("== hierarchy")
        dump(root)
        guard let rig = find(root, where: { $0 is ModelEntity }) as? ModelEntity else { print("FAIL: no ModelEntity"); exit(1) }
        guard var model = rig.model else { print("FAIL: no ModelComponent"); exit(1) }
        guard rig.jointNames.count > 1 else { print("FAIL: no skeleton"); exit(1) }

        // offscreen renderer
        let device = MTLCreateSystemDefaultDevice()!
        let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba8Unorm_srgb, width: width, height: height, mipmapped: false)
        desc.usage = [.renderTarget, .shaderRead]
        desc.storageMode = .shared
        let target = device.makeTexture(descriptor: desc)!
        let renderer = try RealityRenderer()
        renderer.entities.append(root)
        let camera = PerspectiveCamera()
        camera.camera.fieldOfViewInDegrees = 30
        camera.look(at: [0, 0.5, 0], from: [1.6, 0.9, 2.4], relativeTo: nil)
        renderer.entities.append(camera)
        renderer.activeCamera = camera
        let sun = DirectionalLight()
        sun.light.intensity = 4000
        sun.look(at: [0, 0, 0], from: [1, 2, 3], relativeTo: nil)
        renderer.entities.append(sun)
        renderer.cameraSettings.colorBackground = .color(CGColor(red: 0.93, green: 0.93, blue: 0.94, alpha: 1))

        func render(_ name: String, advance dt: TimeInterval = 0) throws {
            let done = DispatchSemaphore(value: 0)
            let output = try RealityRenderer.CameraOutput(.singleProjection(colorTexture: target))
            try renderer.updateAndRender(deltaTime: dt, cameraOutput: output, onComplete: { _ in done.signal() })
            guard done.wait(timeout: .now() + 20) == .success else { print("FAIL: render timeout \(name)"); exit(1) }
            try writePNG(target, to: "\(outDir)/\(name).png")
            print("rendered \(name).png")
        }

        try render("rk_rest")

        // 1. procedural pose through jointTransforms
        let rest = rig.jointTransforms
        var posed = rest
        for i in 1..<posed.count { posed[i].rotation = simd_quatf(angle: .pi / 5, axis: [1, 0, 0]) }
        rig.jointTransforms = posed
        try render("rk_manual_pose")
        rig.jointTransforms = rest

        // 2. the file's animation, played on the rig entity
        guard let timeline = rig.availableAnimations.first else { print("FAIL: rig exposes no animation"); exit(1) }
        print("== timeline '\(timeline.name ?? "")' \(timeline.definition.duration)s, \(type(of: timeline.definition))")
        var controller = rig.playAnimation(timeline, transitionDuration: 0, startsPaused: false)
        try renderer.update(0)  // the first tick only starts the clock
        try render("rk_timeline_1s", advance: 1.0)
        print("   t=\(controller.time) joint[1].rotation=\(rig.jointTransforms[1].rotation.vector)")
        controller.stop()

        // 3. slice the second clip (2 s - 4 s) out of the single timeline
        let view = AnimationView(source: timeline.definition, name: "side_bend", bindTarget: nil, blendLayer: 0,
                                 repeatMode: .none, fillMode: [], trimStart: 2.0, trimEnd: 4.0, trimDuration: nil,
                                 offset: 0, delay: 0, speed: 1)
        let clip = try AnimationResource.generate(with: view)
        controller = rig.playAnimation(clip, transitionDuration: 0, startsPaused: false)
        try renderer.update(0)
        try render("rk_clip_side_bend", advance: 1.0)
        print("== clip '\(clip.name ?? "")' \(clip.definition.duration)s t=\(controller.time) joint[1].rotation=\(rig.jointTransforms[1].rotation.vector)")

        // 4. highlight: rewrite the palette (cell 0 green, cell 1 yellow), nearest filtering, no mipmaps
        let palette = try TextureResource(image: paletteImage([(40, 200, 60), (240, 220, 40), (235, 228, 205), (40, 90, 220)]),
                                          options: .init(semantic: .color, mipmapsMode: .none))
        let sampler = MTLSamplerDescriptor()
        sampler.minFilter = .nearest
        sampler.magFilter = .nearest
        sampler.mipFilter = .notMipmapped
        sampler.sAddressMode = .clampToEdge
        sampler.tAddressMode = .clampToEdge
        for i in model.materials.indices {
            guard var material = model.materials[i] as? PhysicallyBasedMaterial else { print("FAIL: material \(i) is not PBR"); exit(1) }
            material.baseColor = .init(tint: .white, texture: .init(palette, sampler: .init(sampler)))
            model.materials[i] = material
        }
        rig.model = model
        try render("rk_palette_swapped")
        print("OK")
    }

    @MainActor static func dump(_ e: Entity, _ depth: Int = 0) {
        var line = String(repeating: "  ", count: depth) + "- '\(e.name)' \(type(of: e))"
        if let m = e.components[ModelComponent.self] {
            let c = m.mesh.contents
            line += " | models \(c.models.count), parts \(c.models.reduce(0) { $0 + $1.parts.count }), materials \(m.materials.count), skeletons \(c.skeletons.count)"
        }
        if let me = e as? ModelEntity, !me.jointNames.isEmpty { line += " | joints \(me.jointNames)" }
        if !e.availableAnimations.isEmpty {
            line += " | animations " + e.availableAnimations.map { "'\($0.name ?? "")' \($0.definition.duration)s" }.joined(separator: ", ")
        }
        print(line)
        for child in e.children { dump(child, depth + 1) }
    }

    @MainActor static func find(_ e: Entity, where match: (Entity) -> Bool) -> Entity? {
        if match(e) { return e }
        for child in e.children { if let hit = find(child, where: match) { return hit } }
        return nil
    }

    static func paletteImage(_ cells: [(UInt8, UInt8, UInt8)]) -> CGImage {
        let w = cells.count * 4, h = 4
        var px = [UInt8](repeating: 255, count: w * h * 4)
        for y in 0..<h {
            for x in 0..<w {
                let c = cells[x / 4], o = (y * w + x) * 4
                px[o] = c.0; px[o + 1] = c.1; px[o + 2] = c.2
            }
        }
        let ctx = CGContext(data: &px, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
                            space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
        return ctx.makeImage()!
    }

    static func writePNG(_ texture: MTLTexture, to path: String) throws {
        var bytes = [UInt8](repeating: 0, count: width * height * 4)
        texture.getBytes(&bytes, bytesPerRow: width * 4, from: MTLRegionMake2D(0, 0, width, height), mipmapLevel: 0)
        let ctx = CGContext(data: &bytes, width: width, height: height, bitsPerComponent: 8, bytesPerRow: width * 4,
                            space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
        let dest = CGImageDestinationCreateWithURL(URL(fileURLWithPath: path) as CFURL, UTType.png.identifier as CFString, 1, nil)!
        CGImageDestinationAddImage(dest, ctx.makeImage()!, nil)
        CGImageDestinationFinalize(dest)
    }
}
