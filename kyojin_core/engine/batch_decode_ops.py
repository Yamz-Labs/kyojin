"""Pure-Python row helpers of batched decode, shared by the MLX and torch batch paths (no torch, no mlx)."""

def split_rows(seq, n: int, R: int) -> list:
    """n blocks of R rows (lane i owns rows i*R .. i*R+R-1)"""
    return [seq[i * R:(i + 1) * R] for i in range(n)]


def tok_ints(tok, limit=None) -> list:
    """token(s) of a step as host ints: any array with .tolist() (torch / mlx), a list / tuple, or one scalar; first `limit` rows"""
    v = tok.reshape(-1).tolist() if hasattr(tok, "tolist") else (list(tok) if isinstance(tok, (list, tuple)) else [tok])
    return [int(x) for x in v[:limit]]
