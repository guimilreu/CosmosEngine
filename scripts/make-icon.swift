// Draws the icon: a world of dots, a cube lit by a star at its corner.
// Usage: swift scripts/make-icon.swift docs/icon.png
import AppKit

let pixels = 256
let context = CGContext(data: nil, width: pixels, height: pixels, bitsPerComponent: 8, bytesPerRow: 0, space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
let k = CGFloat(pixels) / 1024
context.scaleBy(x: k, y: k)
func color(_ hex: UInt32, _ alpha: CGFloat = 1) -> CGColor {
    CGColor(red: CGFloat(hex >> 16 & 255) / 255, green: CGFloat(hex >> 8 & 255) / 255, blue: CGFloat(hex & 255) / 255, alpha: alpha)
}
func dot(_ x: CGFloat, _ y: CGFloat, _ radius: CGFloat, _ fill: CGColor) {
    context.setFillColor(fill)
    context.fillEllipse(in: CGRect(x: x - radius, y: y - radius, width: radius * 2, height: radius * 2))
}
let shape = CGPath(roundedRect: CGRect(x: 100, y: 100, width: 824, height: 824), cornerWidth: 186, cornerHeight: 186, transform: nil)
context.saveGState()
context.setShadow(offset: CGSize(width: 0, height: -12 * k), blur: 28 * k, color: color(0, 0.32))
context.addPath(shape)
context.setFillColor(color(0x15181F))
context.fillPath()
context.restoreGState()
context.addPath(shape)
context.clip()
let gradient = CGGradient(colorsSpace: nil, colors: [color(0x353E4C), color(0x15181F)] as CFArray, locations: nil)!
context.drawLinearGradient(gradient, start: CGPoint(x: 512, y: 924), end: CGPoint(x: 512, y: 100), options: [])

// The three faces that are in sight share their edges, and the heat falls with the distance to the star.
let ramp: [UInt32] = [0x5B8CFF, 0x9B74FF, 0xCB3D78, 0xF5533D, 0xFF841C, 0xFFD054, 0xFFF6D2]
let last = 5, side: CGFloat = 270, corner = CGPoint(x: 500, y: 490)
let right = CGPoint(x: 0.866, y: 0.5), left = CGPoint(x: -0.866, y: 0.5), down = CGPoint(x: 0, y: -1)
let star = CGPoint(x: corner.x + right.x * side, y: corner.y + right.y * side)
for (a, b, shade) in [(right, left, CGFloat(1)), (right, down, 0.86), (left, down, 0.6)] {
    for i in 0...last {
        for j in 0...last {
            // An edge belongs to the first face that has it.
            if shade == 0.86 && j == 0 || shade == 0.6 && (i == 0 || j == 0) { continue }
            let u = CGFloat(i) / CGFloat(last) * side, v = CGFloat(j) / CGFloat(last) * side
            let x = corner.x + a.x * u + b.x * v, y = corner.y + a.y * u + b.y * v
            let away = hypot(x - star.x, y - star.y)
            guard away > 90 else { continue }
            let heat = min(0.99, max(0.02, shade * (1.12 - away / 560)))
            dot(x, y, 12 + 12 * heat, color(ramp[Int(heat * CGFloat(ramp.count))]))
        }
    }
}
for (radius, hex, alpha) in [(CGFloat(126), UInt32(0xFF8A3D), CGFloat(0.16)), (98, 0xFF8A3D, 0.34), (72, 0xFFD054, 1), (46, 0xFFF6D2, 1)] {
    dot(star.x, star.y, radius, color(hex, alpha))
}
let image = NSBitmapImageRep(cgImage: context.makeImage()!).representation(using: .png, properties: [:])!
try image.write(to: URL(fileURLWithPath: CommandLine.arguments[1]))
