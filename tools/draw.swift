// SPDX-License-Identifier: Apache-2.0
// From the project root, use swift tools/draw.swift to redraw the chart.
import AppKit
import Foundation

let bytes = try Data(contentsOf: URL(fileURLWithPath: "measurements.json"))
let results = try JSONSerialization.jsonObject(with: bytes) as! [String: Any]
func value(_ keys: String...) -> Double {
    var n: Any = results
    for key in keys { n = (n as! [String: Any])[key]! }
    return (n as! NSNumber).doubleValue
}
func f(_ n: Double, _ digits: Int = 2) -> String {
    String(format: "%.*f", locale: Locale(identifier: "en_US_POSIX"), digits, n)
}
let base = 55_709_561_856.0, packed = value("packed_weight_bytes")
let rate = value("paired_speed", "model_summaries", "Trellis Metal", "throughput")
let ora = value("paired_speed", "model_summaries", "Ora 1.9 bpw", "throughput")
let peak = value("standalone", "max_footprint_mib") / 1024
let gain = (rate / ora - 1) * 100
let width = 900, height = 452
let img = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: 2*width, pixelsHigh: 2*height,
    bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
    colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!
NSGraphicsContext.saveGraphicsState()
NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep:img)
let transform = NSAffineTransform()
transform.scale(by:2)
transform.concat()
func color(_ n: Int) -> NSColor {
    NSColor(srgbRed: CGFloat(n>>16)/255, green: CGFloat(n>>8 & 255)/255,
            blue: CGFloat(n & 255)/255, alpha: 1)
}
let ink=color(0x172629), soft=color(0x465b5e), accent=color(0x006653), line=color(0xc1cfcb)
func box(_ x: CGFloat, _ y: CGFloat, _ w: CGFloat, _ h: CGFloat, _ fill:NSColor) {
    fill.setFill()
    NSRect(x:x, y:CGFloat(height)-h-y, width:w, height:h).fill()
}
func text(_ s:String, _ x:CGFloat, _ y:CGFloat, _ size:CGFloat, _ maxWidth:CGFloat,
          _ weight:NSFont.Weight = .medium, _ c:NSColor = ink, right:Bool = false) {
    let font=NSFont.systemFont(ofSize:size,weight:weight)
    let line=NSAttributedString(string:s, attributes:[.font:font, .foregroundColor:c, .kern:-size*0.015])
    let rect=line.size()
    precondition(rect.width <= maxWidth, "Text overflow \(s) \(rect.width)")
    line.draw(at:NSPoint(x:x-(right ? rect.width:0), y:CGFloat(height)-y-rect.height))
}
box(0,0,900,452,color(0xf7f9f7))
text("Text weights",32,21,22,320,.semibold)
text(f(100*(1-packed/base),1)+"% smaller than BF16",868,21,22,462,.semibold,accent,right:true)
text("Original Muse",32,72,20,175,.medium,soft)
box(212,76,507,18,color(0x839895))
text(f(base/1e9)+" GB",868,70,23,140,.semibold,soft,right:true)
text("Trellis Metal",32,116,20,175,.semibold,accent)
box(212,120,507*packed/base,18,accent)
text(f(packed/1e9)+" GB",868,114,23,140,.bold,accent,right:true)
box(32,165,836,1.5,ink)
text("M5 MacBook Air   /   24 GB",32,184,20,400,.semibold)
text("Apple Metal   ·   Text only",868,185,18,390,.medium,soft,right:true)
for (x, n, label) in [(32, f(rate)+" tok/s","Paired decode speed"),
                      (325, f(peak)+" GiB","Standalone peak RAM"),
                      (625, "+"+f(gain,1)+"%","Decode vs. Ora 1.9 bpw")] {
    text(n,CGFloat(x),225,41,264,.bold,accent)
    text(label,CGFloat(x),282,18,254,.semibold)
}
box(32,330,836,1,line)
text("Four short prompts, 256 timed tokens per model, same decoder. Ora reached "+f(ora)+" tok/s.",32,350,17,838,.regular,soft)
text("Peak is the runner’s process footprint with 1,024 context slots. The paired tests used 256.",32,381,17,838,.regular,soft)
text("Quality on 320 development questions was within one answer of Ora.",32,412,17,838,.regular,soft)
NSGraphicsContext.restoreGraphicsState()
try img.representation(using:.png,properties:[:])!.write(to:URL(fileURLWithPath:"trellis-results.png"))
