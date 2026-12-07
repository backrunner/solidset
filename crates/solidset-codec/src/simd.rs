//! Architecture-specialized SIMD kernels (ARM64 NEON & x86-64 AVX2) with clean scalar fallbacks.
//!
//! Used across encoding, decoding, gain augmentation, byte-plane shuffling, and LPC autocorrelation.

/// Multiplies `data` in-place by `gain` using NEON / AVX2 SIMD lanes.
#[inline]
pub fn scale_f32_inplace(data: &mut [f32], gain: f32) {
    if (gain - 1.0).abs() == 0.0 || data.is_empty() {
        return;
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        scale_f32_neon(data, gain);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            unsafe {
                scale_f32_avx2(data, gain);
            }
            return;
        }
    }
    #[allow(unreachable_code)]
    for x in data {
        *x *= gain;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn scale_f32_neon(data: &mut [f32], gain: f32) {
    use std::arch::aarch64::*;
    let vg = vdupq_n_f32(gain);
    let len = data.len();
    let ptr = data.as_mut_ptr();
    let mut i = 0usize;
    while i + 16 <= len {
        unsafe {
            let p0 = ptr.add(i);
            let a0 = vmulq_f32(vld1q_f32(p0), vg);
            let a1 = vmulq_f32(vld1q_f32(p0.add(4)), vg);
            let a2 = vmulq_f32(vld1q_f32(p0.add(8)), vg);
            let a3 = vmulq_f32(vld1q_f32(p0.add(12)), vg);
            vst1q_f32(p0, a0);
            vst1q_f32(p0.add(4), a1);
            vst1q_f32(p0.add(8), a2);
            vst1q_f32(p0.add(12), a3);
        }
        i += 16;
    }
    while i + 4 <= len {
        unsafe {
            let p = ptr.add(i);
            vst1q_f32(p, vmulq_f32(vld1q_f32(p), vg));
        }
        i += 4;
    }
    while i < len {
        unsafe {
            *ptr.add(i) *= gain;
        }
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn scale_f32_avx2(data: &mut [f32], gain: f32) {
    use std::arch::x86_64::*;
    let vg = _mm256_set1_ps(gain);
    let len = data.len();
    let ptr = data.as_mut_ptr();
    let mut i = 0usize;
    while i + 16 <= len {
        unsafe {
            let p0 = ptr.add(i);
            let a0 = _mm256_mul_ps(_mm256_loadu_ps(p0), vg);
            let a1 = _mm256_mul_ps(_mm256_loadu_ps(p0.add(8)), vg);
            _mm256_storeu_ps(p0, a0);
            _mm256_storeu_ps(p0.add(8), a1);
        }
        i += 16;
    }
    while i + 8 <= len {
        unsafe {
            let p = ptr.add(i);
            _mm256_storeu_ps(p, _mm256_mul_ps(_mm256_loadu_ps(p), vg));
        }
        i += 8;
    }
    while i < len {
        unsafe {
            *ptr.add(i) *= gain;
        }
        i += 1;
    }
}

/// Converts `src: &[i32]` into bit-exact `dst[i] = (src[i] as f32) * scale` using NEON / AVX2.
#[inline]
pub fn i32_to_f32_scaled(src: &[i32], scale: f32, dst: &mut Vec<f32>) {
    let n = src.len();
    let base = dst.len();
    dst.resize(base + n, 0.0);
    let out = &mut dst[base..base + n];

    #[cfg(target_arch = "aarch64")]
    unsafe {
        i32_to_f32_scaled_neon(src, scale, out);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            unsafe {
                i32_to_f32_scaled_avx2(src, scale, out);
            }
            return;
        }
    }
    #[allow(unreachable_code)]
    for i in 0..n {
        out[i] = (src[i] as f32) * scale;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn i32_to_f32_scaled_neon(src: &[i32], scale: f32, dst: &mut [f32]) {
    use std::arch::aarch64::*;
    let vs = vdupq_n_f32(scale);
    let len = src.len();
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let mut i = 0usize;
    while i + 8 <= len {
        unsafe {
            let a0 = vmulq_f32(vcvtq_f32_s32(vld1q_s32(sp.add(i))), vs);
            let a1 = vmulq_f32(vcvtq_f32_s32(vld1q_s32(sp.add(i + 4))), vs);
            vst1q_f32(dp.add(i), a0);
            vst1q_f32(dp.add(i + 4), a1);
        }
        i += 8;
    }
    while i < len {
        unsafe {
            *dp.add(i) = (*sp.add(i) as f32) * scale;
        }
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn i32_to_f32_scaled_avx2(src: &[i32], scale: f32, dst: &mut [f32]) {
    use std::arch::x86_64::*;
    let vs = _mm256_set1_ps(scale);
    let len = src.len();
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let mut i = 0usize;
    while i + 8 <= len {
        unsafe {
            let vi = _mm256_loadu_si256(sp.add(i).cast());
            let vf = _mm256_mul_ps(_mm256_cvtepi32_ps(vi), vs);
            _mm256_storeu_ps(dp.add(i), vf);
        }
        i += 8;
    }
    while i < len {
        unsafe {
            *dp.add(i) = (*sp.add(i) as f32) * scale;
        }
        i += 1;
    }
}

/// Converts `src: &[i32]` into bit-exact `dst[i] = ((src[i] as f32) * scale1) * scale2`
/// (preserving the exact two-step IEEE-754 rounding of SoundEx Mid/Side!).
#[inline]
pub fn i32_to_f32_double_scaled(src: &[i32], scale1: f32, scale2: f32, dst: &mut Vec<f32>) {
    let n = src.len();
    let base = dst.len();
    dst.resize(base + n, 0.0);
    let out = &mut dst[base..base + n];

    #[cfg(target_arch = "aarch64")]
    unsafe {
        i32_to_f32_double_scaled_neon(src, scale1, scale2, out);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            unsafe {
                i32_to_f32_double_scaled_avx2(src, scale1, scale2, out);
            }
            return;
        }
    }
    #[allow(unreachable_code)]
    for i in 0..n {
        out[i] = ((src[i] as f32) * scale1) * scale2;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn i32_to_f32_double_scaled_neon(src: &[i32], s1: f32, s2: f32, dst: &mut [f32]) {
    use std::arch::aarch64::*;
    let v1 = vdupq_n_f32(s1);
    let v2 = vdupq_n_f32(s2);
    let len = src.len();
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let mut i = 0usize;
    while i + 8 <= len {
        unsafe {
            let a0 = vmulq_f32(vmulq_f32(vcvtq_f32_s32(vld1q_s32(sp.add(i))), v1), v2);
            let a1 = vmulq_f32(vmulq_f32(vcvtq_f32_s32(vld1q_s32(sp.add(i + 4))), v1), v2);
            vst1q_f32(dp.add(i), a0);
            vst1q_f32(dp.add(i + 4), a1);
        }
        i += 8;
    }
    while i < len {
        unsafe {
            *dp.add(i) = ((*sp.add(i) as f32) * s1) * s2;
        }
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn i32_to_f32_double_scaled_avx2(src: &[i32], s1: f32, s2: f32, dst: &mut [f32]) {
    use std::arch::x86_64::*;
    let v1 = _mm256_set1_ps(s1);
    let v2 = _mm256_set1_ps(s2);
    let len = src.len();
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let mut i = 0usize;
    while i + 8 <= len {
        unsafe {
            let vi = _mm256_loadu_si256(sp.add(i).cast());
            let vf = _mm256_mul_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(vi), v1), v2);
            _mm256_storeu_ps(dp.add(i), vf);
        }
        i += 8;
    }
    while i < len {
        unsafe {
            *dp.add(i) = ((*sp.add(i) as f32) * s1) * s2;
        }
        i += 1;
    }
}

/// Fast dot product over `f64` slices (4-way unrolled accumulator for SIMD/ILP saturation).
#[inline]
pub fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let n = a.len();
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    let mut i = 0usize;
    while i + 4 <= n {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
        i += 4;
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    while i < n {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}

/// Adds `other` to `target` in-place (`target[i] = target[i].wrapping_add(other[i])`),
/// auto-vectorizing cleanly to NEON `vaddq_s32` / AVX2 `_mm256_add_epi32`.
#[inline]
pub fn add_i32_inplace(target: &mut [i32], other: &[i32]) {
    debug_assert_eq!(target.len(), other.len());
    for (t, &o) in target.iter_mut().zip(other.iter()) {
        *t = t.wrapping_add(o);
    }
}
