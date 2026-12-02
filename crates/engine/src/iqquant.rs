//! The "i-quant" families IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S (read only).
//!
//! Every block is turned into small integers, one multiplier per group of 16 or 32 elements and one
//! block scale, so that `w[i] = d * sc[g] * q[i]`; the matrix product in `qmatmul` and the plain
//! decoder in `quant` both use [`unpack`]. The factors that the formats put on the scales
//! (a quarter, a half, an eighth) are folded into `d`; for the IQ1 formats the ±1/8 shift of the
//! code word is folded into the integers (`q = 8 * grid ± 1`, `d / 8`), so nothing is fractional.
//!
//! Checked against reference output of the published Python decoder (test vectors in
//! `iq_test_vectors.in`), not against real model files.
use crate::iqgrids::*;
use crate::quant::{DType, f16_to_f32};

fn rd16(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}
fn rd32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}
fn signed(v: u8, bit: bool) -> i8 {
    if bit { -(v as i8) } else { v as i8 }
}

/// Is `t` one of the formats handled here?
pub fn is_iq(t: DType) -> bool {
    matches!(
        t,
        DType::IQ2XXS
            | DType::IQ2XS
            | DType::IQ2S
            | DType::IQ3XXS
            | DType::IQ3S
            | DType::IQ1S
            | DType::IQ1M
    )
}

/// Decode one 256-element block `b` into `q` (integers) and `sc` (one multiplier per group of
/// `gs` elements). Returns `(gs, d)`; the weight of element `i` is `d * sc[i / gs] * q[i]`.
/// `b` must hold the whole block (`DType::geometry`).
pub fn unpack(t: DType, b: &[u8], q: &mut [i8; 256], sc: &mut [i32; 16]) -> (usize, f32) {
    match t {
        DType::IQ2XXS => {
            let d = f16_to_f32(rd16(b, 0)) / 8.0;
            for ib in 0..8 {
                let a0 = rd32(b, 2 + 8 * ib);
                let a1 = rd32(b, 6 + 8 * ib);
                sc[ib] = 2 * (a1 >> 28) as i32 + 1;
                for l in 0..4 {
                    let g = &IQ2XXS_GRID[((a0 >> (8 * l)) & 0xff) as usize];
                    let s = KSIGNS[((a1 >> (7 * l)) & 127) as usize];
                    for j in 0..8 {
                        q[32 * ib + 8 * l + j] = signed(g[j], (s >> j) & 1 == 1);
                    }
                }
            }
            (32, d)
        }
        DType::IQ2XS => {
            let d = f16_to_f32(rd16(b, 0)) / 8.0;
            for ib in 0..16 {
                let nib = (b[66 + ib / 2] >> (4 * (ib % 2))) & 0xf;
                sc[ib] = 2 * nib as i32 + 1;
                for l in 0..2 {
                    let v = rd16(b, 2 + 2 * (2 * ib + l));
                    let g = &IQ2XS_GRID[(v & 511) as usize];
                    let s = KSIGNS[(v >> 9) as usize];
                    for j in 0..8 {
                        q[16 * ib + 8 * l + j] = signed(g[j], (s >> j) & 1 == 1);
                    }
                }
            }
            (16, d)
        }
        DType::IQ2S => {
            let d = f16_to_f32(rd16(b, 0)) / 8.0;
            for ib in 0..16 {
                let nib = (b[74 + ib / 2] >> (4 * (ib % 2))) & 0xf;
                sc[ib] = 2 * nib as i32 + 1;
            }
            for j in 0..32 {
                let hi = ((b[66 + j / 4] >> (2 * (j % 4))) & 3) as usize;
                let g = &IQ2S_GRID[b[2 + j] as usize | (hi << 8)];
                let s = b[34 + j];
                for k in 0..8 {
                    q[8 * j + k] = signed(g[k], (s >> k) & 1 == 1);
                }
            }
            (16, d)
        }
        DType::IQ3XXS => {
            let d = f16_to_f32(rd16(b, 0)) / 4.0;
            for ib in 0..8 {
                let aux = rd32(b, 66 + 4 * ib);
                sc[ib] = 2 * (aux >> 28) as i32 + 1;
                for l in 0..4 {
                    let s = KSIGNS[((aux >> (7 * l)) & 127) as usize];
                    for h in 0..2 {
                        let g = &IQ3XXS_GRID[b[2 + 8 * ib + 2 * l + h] as usize];
                        for k in 0..4 {
                            let j = 4 * h + k;
                            q[32 * ib + 8 * l + j] = signed(g[k], (s >> j) & 1 == 1);
                        }
                    }
                }
            }
            (32, d)
        }
        DType::IQ3S => {
            let d = f16_to_f32(rd16(b, 0));
            for ib in 0..8 {
                let nib = (b[106 + ib / 2] >> (4 * (ib % 2))) & 0xf;
                sc[ib] = 2 * nib as i32 + 1;
            }
            for j in 0..64 {
                let hi = ((b[66 + j / 8] >> (j % 8)) & 1) as usize;
                let g = &IQ3S_GRID[b[2 + j] as usize | (hi << 8)];
                for k in 0..4 {
                    let e = 4 * j + k;
                    q[e] = signed(g[k], (b[74 + e / 8] >> (e % 8)) & 1 == 1);
                }
            }
            (32, d)
        }
        DType::IQ1S => {
            let d = f16_to_f32(rd16(b, 0)) / 8.0;
            for ib in 0..8 {
                let h = rd16(b, 34 + 2 * ib);
                sc[ib] = 2 * ((h >> 12) & 7) as i32 + 1;
                let sgn: i8 = if h & 0x8000 == 0 { 1 } else { -1 };
                for l in 0..4 {
                    let idx = b[2 + 4 * ib + l] as usize | ((((h >> (3 * l)) & 7) as usize) << 8);
                    let g = &IQ1S_GRID[idx];
                    for j in 0..8 {
                        q[32 * ib + 8 * l + j] = 8 * g[j] + sgn;
                    }
                }
            }
            (32, d)
        }
        DType::IQ1M => {
            // the f16 scale is spread over the top nibbles of the four 16-bit scale words
            let w: [u16; 4] = std::array::from_fn(|i| rd16(b, 48 + 2 * i));
            let bits =
                (w[0] >> 12) | ((w[1] >> 12) << 4) | ((w[2] >> 12) << 8) | ((w[3] >> 12) << 12);
            let d = f16_to_f32(bits) / 8.0;
            for k in 0..16 {
                sc[k] = 2 * ((w[k / 4] >> (3 * (k % 4))) & 7) as i32 + 1;
            }
            for i in 0..32 {
                let nib = (b[32 + i / 2] >> (4 * (i % 2))) & 0xf;
                let idx = b[i] as usize | (((nib & 7) as usize) << 8);
                let sgn: i8 = if nib & 8 == 0 { 1 } else { -1 };
                let g = &IQ1S_GRID[idx];
                for j in 0..8 {
                    q[8 * i + j] = 8 * g[j] + sgn;
                }
            }
            (16, d)
        }
        _ => (32, 0.0),
    }
}

/// Append the 256 decoded values of block `b` to `out`.
pub fn dequant_block(t: DType, b: &[u8], out: &mut Vec<f32>) {
    let (mut q, mut sc) = ([0i8; 256], [0i32; 16]);
    let (gs, d) = unpack(t, b, &mut q, &mut sc);
    for (i, &v) in q.iter().enumerate() {
        out.push(d * sc[i / gs] as f32 * v as f32);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kind(n: &str) -> DType {
        match n {
            "IQ2_XXS" => DType::IQ2XXS,
            "IQ2_XS" => DType::IQ2XS,
            "IQ2_S" => DType::IQ2S,
            "IQ3_XXS" => DType::IQ3XXS,
            "IQ3_S" => DType::IQ3S,
            "IQ1_S" => DType::IQ1S,
            "IQ1_M" => DType::IQ1M,
            _ => panic!("unknown type {n}"),
        }
    }
    fn hex(s: &str) -> Vec<u8> {
        (0..s.len() / 2)
            .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap())
            .collect()
    }

    /// Blocks of random bytes decoded by the published Python reference decoder.
    #[test]
    fn matches_the_reference_decoder() {
        let mut n = 0;
        for line in include_str!("iq_test_vectors.in")
            .lines()
            .filter(|l| !l.is_empty())
        {
            let mut it = line.split(' ');
            let t = kind(it.next().unwrap());
            let block = hex(it.next().unwrap());
            let want: Vec<f32> = hex(it.next().unwrap())
                .chunks_exact(4)
                .map(|c| f32::from_bits(u32::from_be_bytes([c[0], c[1], c[2], c[3]])))
                .collect();
            assert_eq!(block.len(), t.geometry().unwrap().1);
            let mut got = Vec::new();
            dequant_block(t, &block, &mut got);
            assert_eq!(got.len(), 256);
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                let tol = 1e-6 * w.abs().max(1e-3) + 1e-7;
                assert!((g - w).abs() <= tol, "{t:?} element {i}: {g} vs {w}");
            }
            n += 1;
        }
        assert_eq!(n, 28);
    }

    /// The integer product (fast path) and the f32 product (exact path) agree with the plain decoder.
    #[test]
    fn matrix_product_matches_the_decoder() {
        use crate::qmatmul::{qmatvec, qmatvec_exact};
        use std::collections::BTreeMap;
        let mut by: BTreeMap<String, (DType, Vec<u8>)> = BTreeMap::new();
        for line in include_str!("iq_test_vectors.in")
            .lines()
            .filter(|l| !l.is_empty())
        {
            let mut it = line.split(' ');
            let name = it.next().unwrap().to_string();
            let e = by.entry(name.clone()).or_insert((kind(&name), vec![]));
            e.1.extend(hex(it.next().unwrap()));
        }
        let x: Vec<f32> = (0..256)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 25.0)
            .collect();
        for (name, (t, w)) in &by {
            let rows = 4;
            let mut dec = Vec::new();
            for b in w.chunks_exact(t.geometry().unwrap().1) {
                dequant_block(*t, b, &mut dec);
            }
            let (mut fast, mut exact) = (vec![0f32; rows], vec![0f32; rows]);
            qmatvec(*t, w, rows, 256, &x, &mut fast).unwrap();
            qmatvec_exact(*t, w, rows, 256, &x, &mut exact, 1).unwrap();
            let xn = x.iter().map(|v| (*v as f64).powi(2)).sum::<f64>().sqrt();
            for r in 0..rows {
                let row = &dec[r * 256..(r + 1) * 256];
                let want: f64 = row.iter().zip(&x).map(|(a, b)| *a as f64 * *b as f64).sum();
                let scale = row.iter().map(|v| (*v as f64).powi(2)).sum::<f64>().sqrt() * xn;
                assert!(
                    (exact[r] as f64 - want).abs() <= 1e-4 * scale,
                    "{name} exact row {r}"
                );
                assert!(
                    (fast[r] as f64 - want).abs() <= 0.02 * scale,
                    "{name} fast row {r}: {} vs {want}",
                    fast[r]
                );
            }
        }
    }
}
