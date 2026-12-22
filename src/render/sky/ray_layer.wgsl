/** Part of a ray inside a range of altitudes; the earth curves away below it. altitude(t) = h + dy t + bend t^2 */
fn layerSpan(h: f32, dy: f32, bend: f32, lo: f32, hi: f32) -> vec2f {
  let dh = dy * dy - 4.0 * bend * (h - hi);
  if (dh < 0.0) { return vec2f(1.0, 0.0); }
  let r = sqrt(dh);
  var a = 2.0 * (h - hi) / (-dy + r);          // stable form of the smaller root
  if (-dy + r <= 0.0) { a = (-dy - r) / (2.0 * bend); }
  var b = (-dy + r) / (2.0 * bend);
  if (h <= hi) { a = 0.0; }
  a = max(a, 0.0);
  let dl = dy * dy - 4.0 * bend * (h - lo);
  if (dl > 0.0) {
    let q = sqrt(dl);
    let below0 = select((-dy - q) / (2.0 * bend), 2.0 * (h - lo) / (-dy + q), -dy + q > 0.0);
    let below1 = (-dy + q) / (2.0 * bend);
    if (h > lo) { if (below0 > a) { b = min(b, below0); } } else { a = max(a, below1); }
  }
  return vec2f(a, b);
}
const REACH = 70000.0;
