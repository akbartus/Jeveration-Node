// xoshiro256** seeded with splitmix64: the same stream as the C++ engine, so a seed gives the same random draws.
const M = (1n << 64n) - 1n;
const rotl = (x, k) => ((x << BigInt(k)) | (x >> BigInt(64 - k))) & M;

export class Rng {
  constructor(seed) {
    let sd = BigInt.asUintN(64, BigInt(seed));
    this.s = new Array(4);
    for (let i = 0; i < 4; i++) {
      sd = (sd + 0x9E3779B97F4A7C15n) & M;
      let z = sd;
      z = ((z ^ (z >> 30n)) * 0xBF58476D1CE4E5B9n) & M;
      z = ((z ^ (z >> 27n)) * 0x94D049BB133111EBn) & M;
      this.s[i] = z ^ (z >> 31n);
    }
  }

  next() {
    const s = this.s;
    const r = (rotl((s[1] * 5n) & M, 7) * 9n) & M, t = (s[1] << 17n) & M;
    s[2] ^= s[0];
    s[3] ^= s[1];
    s[1] ^= s[2];
    s[0] ^= s[3];
    s[2] ^= t;
    s[3] = rotl(s[3], 45);
    return r;
  }

  uniform() { return Number(this.next() >> 11n) * (1 / 9007199254740992); }   // [0, 1)

  normal() {                                                                    // Box-Muller
    const u1 = 1 - this.uniform(), u2 = this.uniform();
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(6.283185307179586 * u2);
  }
}
