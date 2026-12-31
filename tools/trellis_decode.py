"""Exact inverse of the EXL3 trellis pack: packed int16 trellis [tk, tn, 16K] + K -> the quantised weight wq f16 [tk*16, tn*16] the quantiser (LDLQ) had produced.
Used by the Mac so a remote worker returns only the packed codes (K bits per weight) instead of the dequantised f16 copy (16 bits per weight): same bytes in the pack, ~6-8x fewer download bytes.
Why it is exact: the codebook (mul1, 2^16 states) maps every state to an f16 value; the state of step t is the last 16 bits of the K-bit code stream (tail-biting over the 256 steps of a 16x16 tile);
wq values are those f16 numbers (the worker returns wq.half(), which is lossless for them). Verified bit-for-bit against real worker results (tests/test_trellis_decode.py)."""
import numpy as np

MUL1 = 0x83DCD12D
_CB = []


def _tc_perm():
    p = [0] * 256
    for t in range(32):
        r0 = (t % 4) * 2; c0 = t // 4; c1 = c0 + 8
        for j, (r, c) in enumerate([(r0, c0), (r0 + 1, c0), (r0 + 8, c0), (r0 + 9, c0), (r0, c1), (r0 + 1, c1), (r0 + 8, c1), (r0 + 9, c1)]):
            p[t * 8 + j] = r * 16 + c
    return np.array(p, np.int64)


PERM_I = np.argsort(_tc_perm())


def codebook():
    """f16 [65536]: value of every 16-bit state (same arithmetic as conv_viterbi.table2)."""
    if not _CB:
        st = np.arange(65536, dtype=np.uint64)
        p = (st * np.uint64(MUL1)) & np.uint64(0xFFFFFFFF)
        bsum = (p & 255) + ((p >> 8) & 255) + ((p >> 16) & 255) + (p >> 24)
        r = (np.uint16(0x6400) + bsum.astype(np.uint16)).view(np.float16).astype(np.float64)
        kinv = np.array([0x1EEE], np.uint16).view(np.float16)[0].astype(np.float64)
        kb = np.array([0xC931], np.uint16).view(np.float16)[0].astype(np.float64)
        _CB.append((r * kinv + kb).astype(np.float16))
    return _CB[0]


def unpack_codes(tr, K):
    """int16 [tk, tn, 16K] -> uint16 codes [256, tk*tn] (step-major), inverse of pack_trellis."""
    tk, tn, _ = tr.shape
    w = np.ascontiguousarray(tr).view("<u4").reshape(-1, 8 * K).astype(">u4")
    bits = np.unpackbits(w.view(np.uint8).reshape(-1, 32 * K), axis=1).reshape(-1, 256, K)      # [N, 256, K] MSB first
    c = np.zeros((256, bits.shape[0]), np.uint16)
    bt = bits.transpose(1, 0, 2)
    for j in range(K):
        c |= bt[:, :, j].astype(np.uint16) << (K - 1 - j)
    return c


def decode_wq(tr, K):
    """Packed trellis -> wq f16 [k, n] (same bits as the f16 the worker used to send)."""
    tk, tn, _ = tr.shape
    c = unpack_codes(tr, K)
    s = np.zeros(c.shape[1], np.uint32)
    for t in range(256 - (-(-16 // K)), 256):                                  # tail-biting start: the last codes
        s = ((s << K) | c[t]) & 0xFFFF
    st = np.empty((256, c.shape[1]), np.uint16)
    for t in range(256):
        s = ((s << K) | c[t]) & 0xFFFF
        st[t] = s
    q = codebook()[st.T]                                                       # [N, 256] kernel order
    q = q[:, PERM_I].reshape(tk, tn, 16, 16)
    return np.ascontiguousarray(q.transpose(0, 2, 1, 3).reshape(tk * 16, tn * 16))
