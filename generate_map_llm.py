import json
import os
import re
import ollama
from collections import deque

OUT_DIR = "maps"
OUT_FILE = os.path.join(OUT_DIR, "llm_map.json")

MODEL = "qwen2.5:3b"
SIZE = 4
TRIES = 8

SYSTEM_PROMPT = (
    "Return ONLY strict JSON. No extra text. "
    "JSON schema: {\"holes\": [[x,y], ...]} where x and y are integers."
)

USER_PROMPT = (
    "We are creating a FrozenLake 4x4 map. "
    "S is fixed at (0,0) and G is fixed at (3,3). "
    "Return ONLY JSON with 3 to 6 hole coordinates. "
    "Do NOT include (0,0) or (3,3). "
    "Coordinates must be in range 0..3. "
    "Example: {\"holes\": [[1,1],[2,1],[0,3]]}"
)

def extract_json(text: str):
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None

def build_map_from_holes(holes):
    grid = [["F" for _ in range(SIZE)] for _ in range(SIZE)]
    grid[0][0] = "S"
    grid[SIZE-1][SIZE-1] = "G"

    for xy in holes:
        if (not isinstance(xy, list)) or len(xy) != 2:
            continue
        x, y = xy
        if isinstance(x, int) and isinstance(y, int):
            if 0 <= x < SIZE and 0 <= y < SIZE and (x, y) not in [(0,0), (SIZE-1, SIZE-1)]:
                grid[y][x] = "H"

    return ["".join(row) for row in grid]

def has_path(rows):
    sx, sy = 0, 0
    gx, gy = SIZE-1, SIZE-1
    q = deque([(sx, sy)])
    seen = {(sx, sy)}

    def passable(x, y):
        return rows[y][x] in ("S", "F", "G")

    while q:
        x, y = q.popleft()
        if (x, y) == (gx, gy):
            return True
        for dx, dy in [(1,0),(-1,0),(0,1),(0,-1)]:
            nx, ny = x+dx, y+dy
            if 0 <= nx < SIZE and 0 <= ny < SIZE and (nx, ny) not in seen and passable(nx, ny):
                seen.add((nx, ny))
                q.append((nx, ny))
    return False

def generate_map():
    for _ in range(TRIES):
        resp = ollama.chat(
            model=MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": USER_PROMPT},
            ],
        )
        text = resp["message"]["content"]
        data = extract_json(text)
        if not data or "holes" not in data:
            continue

        rows = build_map_from_holes(data["holes"])

        if has_path(rows):
            return rows, data

    raise RuntimeError("LLM generated holes that block the path too many times.")

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    rows, raw = generate_map()

    payload = {
        "model": MODEL,
        "size": SIZE,
        "holes_from_llm": raw["holes"],
        "map": rows
    }

    with open(OUT_FILE, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print("✅ Saved:", OUT_FILE)
    print("Map:")
    for r in rows:
        print(r)

if __name__ == "__main__":
    main()
