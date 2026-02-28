/*
   Based on keccak256.cl with modifications for zkSync CREATE2 address mining.

   zkSync CREATE2 preimage (160 bytes):
     prefix(32) + sender_padded(32) + salt(32) + bytecodeHash(32) + constructorInputHash(32)

   Since 160 > 136 (keccak-256 rate), two keccak-f permutations are required:
     Block 1: bytes 0-135 (full rate block)
     Block 2: bytes 136-159 (24 bytes) + padding

   Static defines injected by mk_kernel_src_zksync():
     S_1..S_32:    ZKSYNC_CREATE2_PREFIX (bytes 0-31)
     S_33..S_64:   sender padded to 32 bytes (bytes 32-63)
     S_97..S_128:  bytecodeHash (bytes 96-127)
     S_129..S_160: constructorInputHash (bytes 128-159)

   Variable (salt at bytes 64-95):
     d_message[0..23]: 24 random bytes (bytes 64-87)
     get_global_id(0): 4 bytes (bytes 88-91)
     d_nonce[0]:       4 bytes (bytes 92-95)

   Copyright 2018 Lip Wee Yeo Amano (original keccak implementation)
   Modified for zkSync CREATE2 by Frax team.

   Licensed under the Apache License, Version 2.0
*/

/******** Keccak-f[1600] (for finding efficient zkSync addresses) ********/

#define OPENCL_PLATFORM_UNKNOWN 0
#define OPENCL_PLATFORM_AMD   2

#ifndef PLATFORM
# define PLATFORM       OPENCL_PLATFORM_UNKNOWN
#endif

#if PLATFORM == OPENCL_PLATFORM_AMD
# pragma OPENCL EXTENSION   cl_amd_media_ops : enable
#endif

typedef union _nonce_t
{
  ulong   uint64_t;
  uint    uint32_t[2];
  uchar   uint8_t[8];
} nonce_t;

#if PLATFORM == OPENCL_PLATFORM_AMD
static inline ulong rol(const ulong x, const uint s)
{
  uint2 output;
  uint2 x2 = as_uint2(x);

  output = (s > 32u) ? amd_bitalign((x2).yx, (x2).xy, 64u - s) : amd_bitalign((x2).xy, (x2).yx, 32u - s);
  return as_ulong(output);
}
#else
#define rol(x, s) (((x) << s) | ((x) >> (64u - s)))
#endif

#define rol1(x) rol(x, 1u)

#define theta_(m, n, o) \
t = b[m] ^ rol1(b[n]); \
a[o + 0] ^= t; \
a[o + 5] ^= t; \
a[o + 10] ^= t; \
a[o + 15] ^= t; \
a[o + 20] ^= t; \

#define theta() \
b[0] = a[0] ^ a[5] ^ a[10] ^ a[15] ^ a[20]; \
b[1] = a[1] ^ a[6] ^ a[11] ^ a[16] ^ a[21]; \
b[2] = a[2] ^ a[7] ^ a[12] ^ a[17] ^ a[22]; \
b[3] = a[3] ^ a[8] ^ a[13] ^ a[18] ^ a[23]; \
b[4] = a[4] ^ a[9] ^ a[14] ^ a[19] ^ a[24]; \
theta_(4, 1, 0); \
theta_(0, 2, 1); \
theta_(1, 3, 2); \
theta_(2, 4, 3); \
theta_(3, 0, 4);

#define rhoPi_(m, n) t = b[0]; b[0] = a[m]; a[m] = rol(t, n); \

#define rhoPi() t = a[1]; b[0] = a[10]; a[10] = rol1(t); \
rhoPi_(7, 3); \
rhoPi_(11, 6); \
rhoPi_(17, 10); \
rhoPi_(18, 15); \
rhoPi_(3, 21); \
rhoPi_(5, 28); \
rhoPi_(16, 36); \
rhoPi_(8, 45); \
rhoPi_(21, 55); \
rhoPi_(24, 2); \
rhoPi_(4, 14); \
rhoPi_(15, 27); \
rhoPi_(23, 41); \
rhoPi_(19, 56); \
rhoPi_(13, 8); \
rhoPi_(12, 25); \
rhoPi_(2, 43); \
rhoPi_(20, 62); \
rhoPi_(14, 18); \
rhoPi_(22, 39); \
rhoPi_(9, 61); \
rhoPi_(6, 20); \
rhoPi_(1, 44);

#define chi_(n) \
b[0] = a[n + 0]; \
b[1] = a[n + 1]; \
b[2] = a[n + 2]; \
b[3] = a[n + 3]; \
b[4] = a[n + 4]; \
a[n + 0] = b[0] ^ ((~b[1]) & b[2]); \
a[n + 1] = b[1] ^ ((~b[2]) & b[3]); \
a[n + 2] = b[2] ^ ((~b[3]) & b[4]); \
a[n + 3] = b[3] ^ ((~b[4]) & b[0]); \
a[n + 4] = b[4] ^ ((~b[0]) & b[1]);

#define chi() chi_(0); chi_(5); chi_(10); chi_(15); chi_(20);

#define iota(x) a[0] ^= x;

#define iteration(x) theta(); rhoPi(); chi(); iota(x);

/* Full keccak-f[1600] with all 24 rounds fully computed.
   Used for the first block where we need the complete state
   to feed into the second block's XOR. */
static inline void keccakf_full(ulong *a)
{
  ulong b[5];
  ulong t;

  iteration(0x0000000000000001); // round 1
  iteration(0x0000000000008082); // round 2
  iteration(0x800000000000808a); // round 3
  iteration(0x8000000080008000); // round 4
  iteration(0x000000000000808b); // round 5
  iteration(0x0000000080000001); // round 6
  iteration(0x8000000080008081); // round 7
  iteration(0x8000000000008009); // round 8
  iteration(0x000000000000008a); // round 9
  iteration(0x0000000000000088); // round 10
  iteration(0x0000000080008009); // round 11
  iteration(0x000000008000000a); // round 12
  iteration(0x000000008000808b); // round 13
  iteration(0x800000000000008b); // round 14
  iteration(0x8000000000008089); // round 15
  iteration(0x8000000000008003); // round 16
  iteration(0x8000000000008002); // round 17
  iteration(0x8000000000000080); // round 18
  iteration(0x000000000000800a); // round 19
  iteration(0x800000008000000a); // round 20
  iteration(0x8000000080008081); // round 21
  iteration(0x8000000000008080); // round 22
  iteration(0x0000000080000001); // round 23
  iteration(0x8000000080008008); // round 24
}

/* Optimized keccak-f[1600] with partial 24th round.
   Only computes the state lanes needed for address extraction (bytes 12-31).
   Used for the final hash where we only need the address bytes. */
static inline void keccakf(ulong *a)
{
  ulong b[5];
  ulong t;

  iteration(0x0000000000000001); // iteration 1
  iteration(0x0000000000008082); // iteration 2
  iteration(0x800000000000808a); // iteration 3
  iteration(0x8000000080008000); // iteration 4
  iteration(0x000000000000808b); // iteration 5
  iteration(0x0000000080000001); // iteration 6
  iteration(0x8000000080008081); // iteration 7
  iteration(0x8000000000008009); // iteration 8
  iteration(0x000000000000008a); // iteration 9
  iteration(0x0000000000000088); // iteration 10
  iteration(0x0000000080008009); // iteration 11
  iteration(0x000000008000000a); // iteration 12
  iteration(0x000000008000808b); // iteration 13
  iteration(0x800000000000008b); // iteration 14
  iteration(0x8000000000008089); // iteration 15
  iteration(0x8000000000008003); // iteration 16
  iteration(0x8000000000008002); // iteration 17
  iteration(0x8000000000000080); // iteration 18
  iteration(0x000000000000800a); // iteration 19
  iteration(0x800000008000000a); // iteration 20
  iteration(0x8000000080008081); // iteration 21
  iteration(0x8000000000008080); // iteration 22
  iteration(0x0000000080000001); // iteration 23

  // iteration 24 (partial - only compute lanes needed for address at bytes 12-31)

#define o ((uint *)(a))
  // Theta (partial)
  b[0] = a[0] ^ a[5] ^ a[10] ^ a[15] ^ a[20];
  b[1] = a[1] ^ a[6] ^ a[11] ^ a[16] ^ a[21];
  b[2] = a[2] ^ a[7] ^ a[12] ^ a[17] ^ a[22];
  b[3] = a[3] ^ a[8] ^ a[13] ^ a[18] ^ a[23];
  b[4] = a[4] ^ a[9] ^ a[14] ^ a[19] ^ a[24];

  a[0] ^= b[4] ^ rol1(b[1]);
  a[6] ^= b[0] ^ rol1(b[2]);
  a[12] ^= b[1] ^ rol1(b[3]);
  a[18] ^= b[2] ^ rol1(b[4]);
  a[24] ^= b[3] ^ rol1(b[0]);

  // Rho Pi (partial)
  o[3] = (o[13] >> 20) | (o[12] << 12);
  a[2] = rol(a[12], 43);
  a[3] = rol(a[18], 21);
  a[4] = rol(a[24], 14);

  // Chi (partial)
  o[3] ^= ((~o[5]) & o[7]);
  o[4] ^= ((~o[6]) & o[8]);
  o[5] ^= ((~o[7]) & o[9]);
  o[6] ^= ((~o[8]) & o[0]);
  o[7] ^= ((~o[9]) & o[1]);
#undef o
}

#define hasTotal(d) ( \
  (!(d[0])) + (!(d[1])) + (!(d[2])) + (!(d[3])) + \
  (!(d[4])) + (!(d[5])) + (!(d[6])) + (!(d[7])) + \
  (!(d[8])) + (!(d[9])) + (!(d[10])) + (!(d[11])) + \
  (!(d[12])) + (!(d[13])) + (!(d[14])) + (!(d[15])) + \
  (!(d[16])) + (!(d[17])) + (!(d[18])) + (!(d[19])) \
>= TOTAL_ZEROES)

#if LEADING_ZEROES == 8
#define hasLeading(d) (!(((uint*)d)[0]) && !(((uint*)d)[1]))
#elif LEADING_ZEROES == 7
#define hasLeading(d) (!(((uint*)d)[0]) && !(((uint*)d)[1] & 0x00ffffffu))
#elif LEADING_ZEROES == 6
#define hasLeading(d) (!(((uint*)d)[0]) && !(((uint*)d)[1] & 0x0000ffffu))
#elif LEADING_ZEROES == 5
#define hasLeading(d) (!(((uint*)d)[0]) && !(((uint*)d)[1] & 0x000000ffu))
#elif LEADING_ZEROES == 4
#define hasLeading(d) (!(((uint*)d)[0]))
#elif LEADING_ZEROES == 3
#define hasLeading(d) (!(((uint*)d)[0] & 0x00ffffffu))
#elif LEADING_ZEROES == 2
#define hasLeading(d) (!(((uint*)d)[0] & 0x0000ffffu))
#elif LEADING_ZEROES == 1
#define hasLeading(d) (!(((uint*)d)[0] & 0x000000ffu))
#else
static inline bool hasLeading(uchar const *d)
{
#pragma unroll
  for (uint i = 0; i < LEADING_ZEROES; ++i) {
    if (d[i] != 0) return false;
  }
  return true;
}
#endif

__kernel void hashMessage(
  __constant uchar const *d_message,
  __constant uint const *d_nonce,
  __global volatile ulong *restrict solutions
) {

  ulong spongeBuffer[25];

#define sponge ((uchar *) spongeBuffer)
#define digest (sponge + 12)

  nonce_t nonce;

  /* ====== BLOCK 1: bytes 0-135 of the 160-byte message ====== */

  // prefix (32 bytes): sponge[0..31] = keccak256("zksyncCreate2")
  sponge[0] = S_1;
  sponge[1] = S_2;
  sponge[2] = S_3;
  sponge[3] = S_4;
  sponge[4] = S_5;
  sponge[5] = S_6;
  sponge[6] = S_7;
  sponge[7] = S_8;
  sponge[8] = S_9;
  sponge[9] = S_10;
  sponge[10] = S_11;
  sponge[11] = S_12;
  sponge[12] = S_13;
  sponge[13] = S_14;
  sponge[14] = S_15;
  sponge[15] = S_16;
  sponge[16] = S_17;
  sponge[17] = S_18;
  sponge[18] = S_19;
  sponge[19] = S_20;
  sponge[20] = S_21;
  sponge[21] = S_22;
  sponge[22] = S_23;
  sponge[23] = S_24;
  sponge[24] = S_25;
  sponge[25] = S_26;
  sponge[26] = S_27;
  sponge[27] = S_28;
  sponge[28] = S_29;
  sponge[29] = S_30;
  sponge[30] = S_31;
  sponge[31] = S_32;

  // sender padded to 32 bytes: sponge[32..63]
  sponge[32] = S_33;
  sponge[33] = S_34;
  sponge[34] = S_35;
  sponge[35] = S_36;
  sponge[36] = S_37;
  sponge[37] = S_38;
  sponge[38] = S_39;
  sponge[39] = S_40;
  sponge[40] = S_41;
  sponge[41] = S_42;
  sponge[42] = S_43;
  sponge[43] = S_44;
  sponge[44] = S_45;
  sponge[45] = S_46;
  sponge[46] = S_47;
  sponge[47] = S_48;
  sponge[48] = S_49;
  sponge[49] = S_50;
  sponge[50] = S_51;
  sponge[51] = S_52;
  sponge[52] = S_53;
  sponge[53] = S_54;
  sponge[54] = S_55;
  sponge[55] = S_56;
  sponge[56] = S_57;
  sponge[57] = S_58;
  sponge[58] = S_59;
  sponge[59] = S_60;
  sponge[60] = S_61;
  sponge[61] = S_62;
  sponge[62] = S_63;
  sponge[63] = S_64;

  // salt - random part (24 bytes): sponge[64..87]
  sponge[64] = d_message[0];
  sponge[65] = d_message[1];
  sponge[66] = d_message[2];
  sponge[67] = d_message[3];
  sponge[68] = d_message[4];
  sponge[69] = d_message[5];
  sponge[70] = d_message[6];
  sponge[71] = d_message[7];
  sponge[72] = d_message[8];
  sponge[73] = d_message[9];
  sponge[74] = d_message[10];
  sponge[75] = d_message[11];
  sponge[76] = d_message[12];
  sponge[77] = d_message[13];
  sponge[78] = d_message[14];
  sponge[79] = d_message[15];
  sponge[80] = d_message[16];
  sponge[81] = d_message[17];
  sponge[82] = d_message[18];
  sponge[83] = d_message[19];
  sponge[84] = d_message[20];
  sponge[85] = d_message[21];
  sponge[86] = d_message[22];
  sponge[87] = d_message[23];

  // salt - nonce part (8 bytes): sponge[88..95]
  nonce.uint32_t[0] = get_global_id(0);
  nonce.uint32_t[1] = d_nonce[0];
  sponge[88] = nonce.uint8_t[0];
  sponge[89] = nonce.uint8_t[1];
  sponge[90] = nonce.uint8_t[2];
  sponge[91] = nonce.uint8_t[3];
  sponge[92] = nonce.uint8_t[4];
  sponge[93] = nonce.uint8_t[5];
  sponge[94] = nonce.uint8_t[6];
  sponge[95] = nonce.uint8_t[7];

  // bytecodeHash (32 bytes): sponge[96..127]
  sponge[96] = S_97;
  sponge[97] = S_98;
  sponge[98] = S_99;
  sponge[99] = S_100;
  sponge[100] = S_101;
  sponge[101] = S_102;
  sponge[102] = S_103;
  sponge[103] = S_104;
  sponge[104] = S_105;
  sponge[105] = S_106;
  sponge[106] = S_107;
  sponge[107] = S_108;
  sponge[108] = S_109;
  sponge[109] = S_110;
  sponge[110] = S_111;
  sponge[111] = S_112;
  sponge[112] = S_113;
  sponge[113] = S_114;
  sponge[114] = S_115;
  sponge[115] = S_116;
  sponge[116] = S_117;
  sponge[117] = S_118;
  sponge[118] = S_119;
  sponge[119] = S_120;
  sponge[120] = S_121;
  sponge[121] = S_122;
  sponge[122] = S_123;
  sponge[123] = S_124;
  sponge[124] = S_125;
  sponge[125] = S_126;
  sponge[126] = S_127;
  sponge[127] = S_128;

  // constructorInputHash - first 8 bytes: sponge[128..135]
  sponge[128] = S_129;
  sponge[129] = S_130;
  sponge[130] = S_131;
  sponge[131] = S_132;
  sponge[132] = S_133;
  sponge[133] = S_134;
  sponge[134] = S_135;
  sponge[135] = S_136;

  // zero out capacity portion (bytes 136-199) for first block
#pragma unroll
  for (int i = 136; i < 200; ++i)
    sponge[i] = 0;

  // first keccak-f permutation (FULL - we need the complete state for block 2)
  keccakf_full(spongeBuffer);

  /* ====== BLOCK 2: bytes 136-159 (remaining 24 bytes) + padding ====== */

  // XOR remaining 24 bytes of constructorInputHash into sponge[0..23]
  sponge[0] ^= S_137;
  sponge[1] ^= S_138;
  sponge[2] ^= S_139;
  sponge[3] ^= S_140;
  sponge[4] ^= S_141;
  sponge[5] ^= S_142;
  sponge[6] ^= S_143;
  sponge[7] ^= S_144;
  sponge[8] ^= S_145;
  sponge[9] ^= S_146;
  sponge[10] ^= S_147;
  sponge[11] ^= S_148;
  sponge[12] ^= S_149;
  sponge[13] ^= S_150;
  sponge[14] ^= S_151;
  sponge[15] ^= S_152;
  sponge[16] ^= S_153;
  sponge[17] ^= S_154;
  sponge[18] ^= S_155;
  sponge[19] ^= S_156;
  sponge[20] ^= S_157;
  sponge[21] ^= S_158;
  sponge[22] ^= S_159;
  sponge[23] ^= S_160;

  // keccak padding
  sponge[24] ^= 0x01u;
  sponge[135] ^= 0x80u;

  // second keccak-f permutation (partial optimization for address extraction)
  keccakf(spongeBuffer);

  // determine if the address meets the constraints
  if (
    hasLeading(digest)
#if TOTAL_ZEROES <= 20
    || hasTotal(digest)
#endif
  ) {
    solutions[0] = nonce.uint64_t;
  }
}
