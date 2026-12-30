use std::cmp::Ordering;

const PAST_I64: f64 = 9_223_372_036_854_775_808.0;

#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub fn int_against_float(i: i64, f: f64) -> Option<Ordering> {
    if f.is_nan() {
        return None;
    }
    if f >= PAST_I64 {
        return Some(Ordering::Less);
    }
    if f < -PAST_I64 {
        return Some(Ordering::Greater);
    }
    let whole = f.trunc();
    match i.cmp(&(whole as i64)) {
        Ordering::Equal => whole.partial_cmp(&f),
        apart => Some(apart),
    }
}

#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub fn float_as_int(f: f64) -> Option<i64> {
    let whole = f.trunc();
    (int_against_float(whole as i64, f) == Some(Ordering::Equal)).then_some(whole as i64)
}
