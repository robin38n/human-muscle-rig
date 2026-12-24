// rkcheck <usdz> <metadata.json> <fixtures dir> <output dir> [--lite | --cover]
import Foundation
import RealityKit

struct Report: Encodable {
    struct ShotInfo: Encodable { let name: String; let mode: String; let coverage: Double; let highlight: Double }
    let os: String
    let camera: String
    let layerMapping: String
    let checks: [CheckResult]
    let shots: [ShotInfo]
    let ok: Bool
}

/// The lighter model's shots in shots.json (`lite`), beside the full model's.
struct LiteShots: Decodable { let lite: [Shots.Shot]? }

@main struct RKCheck {
    @MainActor static func main() {
        let args = CommandLine.arguments
        guard args.count == 5 || (args.count == 6 && ["--lite", "--cover"].contains(args[5])) else {
            print("usage: rkcheck <usdz> <metadata.json> <fixtures dir> <output dir> [--lite | --cover]")
            exit(64)
        }
        do {
            if args.last == "--cover" {
                exit(try CoverCheck.run(usdz: args[1], metadataPath: args[2], fixtures: args[3], out: args[4]) ? 0 : 1)
            }
            exit(try run(usdz: args[1], metadataPath: args[2], fixtures: args[3], out: args[4], lite: args.count == 6) ? 0 : 1)
        } catch {
            print("rkcheck failed: \(error)")
            exit(2)
        }
    }

    /// With `lite` the file is the lighter model (`variants.lite`): its one layer, its shots and its reference.
    @MainActor static func run(usdz: String, metadataPath: String, fixtures: String, out: String, lite: Bool) throws -> Bool {
        let meta = try loadJSON(Metadata.self, metadataPath)
        var shots = try loadJSON(Shots.self, fixtures + "/shots.json")
        let reference = try loadJSON(Reference.self, fixtures + (lite ? "/reference-lite.json" : "/reference.json"))
        var layers = meta.layers
        var doubleSided = false
        if lite {
            guard let variant = meta.variants?.lite else { throw RKError("metadata has no variants.lite") }
            // the one layer spans every cell; its colours come from the full model's layer ranges
            layers = variant.layers.map {
                Metadata.Layer(id: $0.id, index: $0.index, usdPrim: $0.usdPrim, defaultColor: meta.layers[0].defaultColor,
                               cells: [0, meta.palette.cells - 1], moreCells: nil)
            }
            doubleSided = variant.doubleSided
            shots = Shots(size: shots.size, highlightColor: shots.highlightColor, roleColors: shots.roleColors,
                          xrayOpacity: shots.xrayOpacity,
                          shots: try loadJSON(LiteShots.self, fixtures + "/shots.json").lite ?? [])
        }
        try FileManager.default.createDirectory(atPath: out, withIntermediateDirectories: true)

        let scene = try FigureScene(usdz: usdz, meta: meta, size: shots.size)
        guard let model = scene.rig.model else { throw RKError("rig has no model") }
        let mapping = Materials.mapLayers(layers, model: model)
        let checker = Checker(scene: scene, meta: meta, reference: reference, mapping: mapping, layers: layers)

        // restPose must run before anything plays
        let restPose = checker.restPose()
        var checks = [checker.fileLoads(), checker.jointNames(), checker.timeline(), try checker.jointSamples(), restPose]
        checks.append(checker.paletteSwap())
        checks.append(try checker.clipFiles(directory: (usdz as NSString).deletingLastPathComponent))
        checks.append(checker.setupFiles())
        // the examples beside the metadata and the baked file of them that the build leaves among the fixtures
        let motion = Result {
            try MotionInput(meta: meta, folder: URL(fileURLWithPath: metadataPath).deletingLastPathComponent(),
                            bakedURL: URL(fileURLWithPath: fixtures + "/baked.json"))
        }
        checks.append(checker.motionFiles(motion))
        checks.append(try checker.motionPlayback(motion))
        let ports = Result {
            try PortsInput(folder: URL(fileURLWithPath: metadataPath).deletingLastPathComponent(), metadataPath: metadataPath)
        }
        checks.append(checker.portsFile(ports))
        checks.append(try checker.compactClips(folder: URL(fileURLWithPath: usdz).deletingLastPathComponent()))
        if lite {
            checks.append(try checker.lightWithoutTimeline(directory: (usdz as NSString).deletingLastPathComponent,
                                                           shots: shots.shots))
        }

        let originals = model.materials
        var shotInfos: [Report.ShotInfo] = []
        var shotsOK = true
        var missingHighlight: [String] = []
        for shot in shots.shots {
            let px = try render(shot, scene: scene, originals: originals, layers: layers, mapping: mapping, meta: meta,
                                shots: shots, doubleSided: doubleSided)
            try scene.writePNG(px, to: "\(out)/\(shot.name).png")
            let cov = Checker.coverage(px)
            let red = Checker.highlightFraction(px)
            shotInfos.append(.init(name: shot.name, mode: shot.mode, coverage: cov, highlight: red))
            shotsOK = shotsOK && cov > 0.02
            if !shot.highlightCells.isEmpty && red < 0.002 { missingHighlight.append(shot.name) }
        }
        let minCov = shotInfos.map(\.coverage).min() ?? 0
        checks.append(.init(name: "7 every shot renders a non-empty image", ok: shotsOK && !shotInfos.isEmpty,
                            detail: "\(shotInfos.count) shots, min covered fraction \(String(format: "%.3f", minCov))"))
        checks.append(.init(name: "8 highlighted shots show the highlight colour", ok: missingHighlight.isEmpty,
                            detail: missingHighlight.isEmpty ? "all highlighted shots contain highlight-coloured pixels"
                                : "no highlight visible in: \(missingHighlight.joined(separator: ", "))"))

        // equipment: a shot with a setup covers more of the picture with it than without, by half a percent: thin rings
        // on long straps add 0.87 % in ring_hang_q, one ring of the pair half that, no props nothing (ADR 40)
        var bare: [String] = []
        for shot in shots.shots where shot.setup != nil {
            let px = try render(shot, scene: scene, originals: originals, layers: layers, mapping: mapping, meta: meta,
                                shots: shots, doubleSided: doubleSided, equipment: false)
            let with = shotInfos.first { $0.name == shot.name }?.coverage ?? 0
            let without = Checker.coverage(px)
            if with < without + 0.005 {
                bare.append("\(shot.name) (\(String(format: "%.2f", with * 100))% of the picture with it, "
                            + "\(String(format: "%.2f", without * 100))% without)")
            }
        }
        let equipped = shots.shots.filter { $0.setup != nil }.count
        checks.append(.init(name: "11 shots with a setup show its props", ok: bare.isEmpty && equipped > 0,
                            detail: bare.isEmpty ? "\(equipped) shots cover more of the picture with their equipment"
                                : "no props visible in: \(bare.joined(separator: ", "))"))
        if lite {
            let configured = try Materials.configure(originals: originals, layers: layers, mapping: mapping, meta: meta,
                                                     shots: shots, shot: shots.shots[0], doubleSided: doubleSided)
            checks.append(checker.faceCulling(originals: originals, configured: configured, doubleSided: doubleSided))
        }

        let ok = checks.allSatisfy(\.ok)
        let os = ProcessInfo.processInfo.operatingSystemVersionString
        let report = Report(os: os, camera: "OrthographicCameraComponent (scale = height/2, vertical)",
                            layerMapping: mapping.method, checks: checks, shots: shotInfos, ok: ok)
        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        try enc.encode(report).write(to: URL(fileURLWithPath: out + "/rkcheck.json"))
        printSummary(report)
        return ok
    }

    @MainActor static func render(_ shot: Shots.Shot, scene: FigureScene, originals: [any Material], layers: [Metadata.Layer],
                                  mapping: LayerMapping, meta: Metadata, shots: Shots, doubleSided: Bool,
                                  equipment: Bool = true) throws -> [UInt8] {
        let materials = try Materials.configure(originals: originals, layers: layers, mapping: mapping, meta: meta,
                                                shots: shots, shot: shot, doubleSided: doubleSided)
        scene.rig.model?.materials = materials
        scene.setVeil(try Materials.veil(originals: originals, layers: layers, mapping: mapping, meta: meta, shots: shots,
                                         shot: shot))
        scene.showSetup(equipment ? shot.setup : nil)
        scene.placeCamera(shot)
        if let name = shot.pose {
            try scene.pose(named: name)
            scene.placeEquipment(setup: shot.setup, hold: meta.poses[name]?.hold)  // rings and bands (Rings.swift)
        } else {
            try scene.pose(clip: shot.clip.flatMap { meta.clip(named: $0) }, time: shot.time)
        }
        return try scene.renderPixels()
    }

    static func printSummary(_ r: Report) {
        print("OS \(r.os)\ncamera: \(r.camera)\nlayer mapping: \(r.layerMapping)\n")
        for c in r.checks { print("[\(c.ok ? "PASS" : "FAIL")] \(c.name)\n       \(c.detail)") }
        print("")
        for s in r.shots { print("  \(s.name) (\(s.mode)): covered \(String(format: "%.1f", s.coverage * 100))%") }
        print("\n\(r.ok ? "ALL CHECKS PASSED" : "CHECKS FAILED")")
    }
}
