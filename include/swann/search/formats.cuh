// Stored vector formats (fp32, fp16, packed 8/4/2/1-bit) and their unpacking.
#pragma once

#include "swann/search/common.cuh"

// Lanes of one team occupy a contiguous sub-warp segment. Every shuffle below
// names exactly that segment: teams diverge from each other (a team may skip an
// already-visited neighbour), so a full-warp mask would be a lie.
template <int TEAM>
__device__ __forceinline__ unsigned team_mask(int tid) {
    if (TEAM == 32) return 0xffffffffu;
    return (((1u << TEAM) - 1u) << (((tid % 32) / TEAM) * TEAM));
}

// The search reads one full vector per distance and does one multiply-add per
// element, so it is bound by how many bytes a candidate costs, not by the
// arithmetic -- measured at 1.76 TB/s on a part whose HBM is about 1.8. Storing
// the corpus in half therefore buys close to the factor its size says it should.
// The query stays in fp32 in shared memory and accumulation stays in fp32: only
// the bytes crossing the bus shrink.
// A lane loads 16 bytes at a time -- 4 floats or 8 halves -- so a 32-lane team
// pulls 512 contiguous bytes per step. Element-at-a-time half loads move two
// bytes per lane per instruction and leave most of the bus idle, which is the
// difference between 1.3 and 1.8 TB/s on this part.
// A fourth storage width: two signed 4-bit values per byte, with a per-vector
// scale carried alongside. 16 bytes is then 32 values, so one lane's load covers
// four times what fp32 does. The query stays fp32 and the accumulation stays
// fp32 -- only the stored side is narrow (asymmetric scoring) -- and the corpus is
// rotated offline so a per-vector scale is not set by one outlier coordinate.
//
// The width is chosen for the hardware and not for the error. A nibble is two
// per byte and 32 per 16-byte load; 3 bits would save a further 25% and needs a
// shift-and-mask chain, and 7 bits saves 12.5% against a byte and needs the same
// chain. What the error costs is recovered by rescoring the queue (rerank).
struct nib4 { unsigned char b; };      // two 4-bit values a byte
struct nib2 { unsigned char b; };      // four 2-bit values a byte
// 1-bit format: one sign bit per dimension, uncentred, so the score is
// sc * <q, sign(x)> and the whole corpus costs d/8 bytes a vector. A set bit
// is +1 and a clear one -1; decoding is one XOR into the fp32 sign bit.
struct nib1 { unsigned char b; };      // eight 1-bit signs a byte
// One byte a value, offset-binary (q + 128). Read on the Tensor Core path by
// int8 MMAs as stored, with no widening; on CUDA cores by unpack_narrow.
struct nib8 { unsigned char b; };

template <typename T> struct Vec;
template <> struct Vec<float>  { static const int N = 4; };
template <> struct Vec<__half> { static const int N = 8; };
// Values per lane load. Both narrow types read one 32-bit word, which is 8
// values at 4 bits and 16 at 2. The width is a register decision and was
// measured: nib4 at 32 values a load (16 bytes) ran 29.1 ms where 8 runs 16.6,
// because buf[32] costs the occupancy the bytes were saving.
template <> struct Vec<nib4>   { static const int N = 8; };
template <> struct Vec<nib2>   { static const int N = 16; };
template <> struct Vec<nib1>   { static const int N = 32; };
template <> struct Vec<nib8>   { static const int N = 8; };

// Bits per stored value, and the offset the packing adds so the exponent trick
// below yields a signed value with one subtract.
template <typename T> struct Narrow { static const int BITS = 0, OFF = 0; };
template <> struct Narrow<nib4> { static const int BITS = 4, OFF = 8; };
template <> struct Narrow<nib2> { static const int BITS = 2, OFF = 2; };
template <> struct Narrow<nib1> { static const int BITS = 1, OFF = 0; };
template <> struct Narrow<nib8> { static const int BITS = 8, OFF = 128; };

// Elements per row differ from bytes per row once a value is narrower than a
// byte, so the two pointer steps are named rather than open-coded.
template <typename T>
__device__ __forceinline__ const T* row_ptr(const T* X, size_t v, int dim) {
    return X + v * (size_t)dim;
}
template <>
__device__ __forceinline__ const nib4* row_ptr<nib4>(const nib4* X, size_t v, int dim) {
    return X + v * (size_t)(dim >> 1);
}
template <>
__device__ __forceinline__ const nib2* row_ptr<nib2>(const nib2* X, size_t v, int dim) {
    return X + v * (size_t)(dim >> 2);
}
template <>
__device__ __forceinline__ const nib1* row_ptr<nib1>(const nib1* X, size_t v, int dim) {
    return X + v * (size_t)(dim >> 3);
}
template <typename T>
__device__ __forceinline__ const T* off_ptr(const T* p, int base) { return p + base; }
template <>
__device__ __forceinline__ const nib4* off_ptr<nib4>(const nib4* p, int base) {
    return p + (base >> 1);                    // base is a multiple of 8 here
}
template <>
__device__ __forceinline__ const nib2* off_ptr<nib2>(const nib2* p, int base) {
    return p + (base >> 2);                    // base is a multiple of 16 here
}
template <>
__device__ __forceinline__ const nib1* off_ptr<nib1>(const nib1* p, int base) {
    return p + (base >> 3);                    // base is a multiple of 32 here
}

// One lane's load, split from its unpacking so that team_dist can put several
// loads in flight before it converts any of them: BYTES per load (16 for fp32
// and fp16, Vec<T>::N * BITS / 8 for the narrow formats) held as 32-bit words.
// A 16-byte load is one uint4; narrower ones are read a word at a time, as
// before the split.
template <typename T> struct RawBytes { static const int N = 16; };
template <> struct RawBytes<nib4> { static const int N = 4; };
template <> struct RawBytes<nib2> { static const int N = 4; };
template <> struct RawBytes<nib1> { static const int N = 4; };
template <> struct RawBytes<nib8> { static const int N = 8; };
template <typename T> struct Raw { unsigned w[RawBytes<T>::N / 4]; };

template <typename T>
__device__ __forceinline__ Raw<T> load_raw(const T* p) {
    Raw<T> r;
    if constexpr (RawBytes<T>::N == 16) {
        const uint4 v = *reinterpret_cast<const uint4*>(p);
        r.w[0] = v.x; r.w[1] = v.y; r.w[2] = v.z; r.w[3] = v.w;
    } else {
        const unsigned* u = reinterpret_cast<const unsigned*>(p);
        #pragma unroll
        for (int j = 0; j < RawBytes<T>::N / 4; ++j) r.w[j] = u[j];
    }
    return r;
}

template <typename T>
__device__ __forceinline__ void unpack_vec(const Raw<T>& r, float* out);

template <>
__device__ __forceinline__ void unpack_vec<float>(const Raw<float>& r, float* out) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) out[i] = __uint_as_float(r.w[i]);
}

template <>
__device__ __forceinline__ void unpack_vec<__half>(const Raw<__half>& r, float* out) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&r.w[i]));
        out[2 * i] = f.x; out[2 * i + 1] = f.y;
    }
}

// Unpacking is the whole cost of a narrow vector, so it is done with the
// exponent trick rather than with integer arithmetic and a conversion. The fp32
// bit pattern 0x4B400000 is 12582912.0 = 1.5 * 2^23, the value at which the
// mantissa's last bits are the integers: OR a nibble into it and the float
// reads 12582912 + n. One subtract of (12582912 + 8) then gives n - 8, which is
// the signed value, with no sign-extend and no int-to-float unit.
//
// Four instructions a value instead of about fifteen. Measured on MS MARCO at
// eps=0.11, the straightforward version ran 29.6 ms against fp16's 26.2 -- the
// bytes were a quarter and the arithmetic was not -- which is the same trap the
// sign-code filter fell into.
// The straightforward version -- shift, mask, sign-extend, convert -- ran 4-bit
// at 29.6 ms against fp16's 26.1: a quarter of the bytes and none of the
// arithmetic, which is the trap the sign-code filter fell into as well.
//
// NIB_MAGIC_F is 1.5 * 2^23 exactly; `unpack_narrow` adds Narrow<T>::OFF to it to
// get the bias it subtracts. Defining it with the offset already folded in and
// then adding OFF again maps 7 to -1 and -8 to 0 -- a kernel that runs clean and
// returns recall 0 -- so the offset belongs at the one place that knows T.
#define NIB_MAGIC_U 0x4B400000u
#define NIB_MAGIC_F 12582912.0f

template <typename T>
__device__ __forceinline__ void unpack_narrow(const Raw<T>& r, float* out) {
    constexpr int B = Narrow<T>::BITS;
    constexpr int PER = 32 / B;
    constexpr int W = RawBytes<T>::N / 4;
    constexpr unsigned MASK = (1u << B) - 1u;
    const float bias = NIB_MAGIC_F + (float)Narrow<T>::OFF;
    #pragma unroll
    for (int j = 0; j < W; ++j) {
        const unsigned w = r.w[j];
        #pragma unroll
        for (int i = 0; i < PER; ++i)
            out[j * PER + i] = __int_as_float(NIB_MAGIC_U | ((w >> (B * i)) & MASK)) - bias;
    }
}

template <>
__device__ __forceinline__ void unpack_vec<nib4>(const Raw<nib4>& r, float* out) {
    unpack_narrow<nib4>(r, out);
}

template <>
__device__ __forceinline__ void unpack_vec<nib2>(const Raw<nib2>& r, float* out) {
    unpack_narrow<nib2>(r, out);
}

template <>
__device__ __forceinline__ void unpack_vec<nib8>(const Raw<nib8>& r, float* out) {
    unpack_narrow<nib8>(r, out);
}

// -1.0f is 0xBF800000; XOR-ing bit i into the sign position flips it to +1.0f
// when the bit is set. Two integer ops a value, no conversion.
template <>
__device__ __forceinline__ void unpack_vec<nib1>(const Raw<nib1>& r, float* out) {
    const unsigned w = r.w[0];
    #pragma unroll
    for (int i = 0; i < 32; ++i)
        out[i] = __uint_as_float(0xBF800000u ^ (((w >> i) & 1u) << 31));
}
