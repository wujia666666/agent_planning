# -*- coding: utf-8 -*-
"""实验二 FAISS 知识库检索模块（支持进程内 FAISS 与持久化 FAISS_PYTHON Worker 双模式）。"""

import argparse
import json
import os
import re
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

from config import CHUNKS_META_PATH, EMBEDDING_MODEL_PATH, FAISS_INDEX_PATH, KNOWLEDGE_DIR

try:
    import faiss
    import numpy as np
    from sentence_transformers import SentenceTransformer

    HAS_LOCAL_FAISS = True
except ImportError:
    HAS_LOCAL_FAISS = False


def _safe_read_index(path: Path) -> Any:
    """跨平台读取 FAISS 索引：C++ 文件接口在 Windows 非 ASCII 路径下会失败，改用 Python 字节流。"""
    try:
        return faiss.read_index(str(path))
    except Exception:
        data = Path(path).read_bytes()
        return faiss.deserialize_index(np.frombuffer(data, dtype=np.uint8))


def _safe_write_index(index: Any, path: Path) -> None:
    """跨平台写入 FAISS 索引，规避 Windows 非 ASCII 路径问题。"""
    try:
        faiss.write_index(index, str(path))
    except Exception:
        Path(path).write_bytes(faiss.serialize_index(index).tobytes())


def resolve_faiss_python() -> Optional[Path]:
    """读取本项目 .env 中配置的 FAISS_PYTHON 解释器（仅在当前环境缺少 faiss 时使用）。"""
    env_py = os.getenv("FAISS_PYTHON", "").strip()
    if env_py and Path(env_py).exists():
        return Path(env_py)
    return None


def split_knowledge_document(file_path: Path, max_chars: int = 240) -> List[Dict[str, str]]:
    text = file_path.read_text(encoding="utf-8").replace("\r\n", "\n")
    category = file_path.stem
    sections = re.split(r"(?m)^(?=【[^】]+】)", text)
    chunks: List[Dict[str, str]] = []

    for sec in sections:
        cleaned = sec.strip()
        if not cleaned or (cleaned.startswith("#") and "\n" not in cleaned):
            continue
        lines = [line.strip() for line in cleaned.splitlines() if line.strip() and not line.strip().startswith("# ")]
        block = "\n".join(lines)
        if not block:
            continue
        if len(block) <= max_chars:
            chunks.append({"source": file_path.name, "category": category, "text": block})
        else:
            start = 0
            while start < len(block):
                end = start + max_chars
                chunks.append({"source": file_path.name, "category": category, "text": block[start:end]})
                if end >= len(block):
                    break
                start += max_chars - 30
    return chunks


class FaissKnowledgeBase:
    def __init__(
        self,
        knowledge_dir: Path = KNOWLEDGE_DIR,
        index_path: Path = FAISS_INDEX_PATH,
        meta_path: Path = CHUNKS_META_PATH,
        model_path: str = EMBEDDING_MODEL_PATH,
    ):
        self.knowledge_dir = Path(knowledge_dir)
        self.index_path = Path(index_path)
        self.meta_path = Path(meta_path)
        self.model_path = model_path
        self._model: Any = None
        self.index: Any = None
        self.chunks: List[Dict[str, str]] = []
        self._worker_lock = threading.Lock()
        self._worker_proc: Optional[subprocess.Popen[str]] = None

    @property
    def model(self) -> Any:
        if self._model is None:
            is_local = Path(self.model_path).exists()
            if is_local:
                os.environ.setdefault("HF_HUB_OFFLINE", "1")
                os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
            self._model = SentenceTransformer(self.model_path, local_files_only=is_local)
        return self._model

    def _ensure_worker(self) -> subprocess.Popen[str]:
        if self._worker_proc is not None and self._worker_proc.poll() is None:
            return self._worker_proc

        faiss_py = resolve_faiss_python()
        if not faiss_py:
            raise RuntimeError("当前环境缺少 faiss/sentence-transformers，且未在 .env 中配置 FAISS_PYTHON")

        cmd = [
            str(faiss_py),
            "-u",
            str(Path(__file__).resolve()),
            "--action",
            "worker",
            "--knowledge-dir",
            str(self.knowledge_dir),
            "--index-path",
            str(self.index_path),
            "--meta-path",
            str(self.meta_path),
            "--model-path",
            str(self.model_path),
        ]
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        assert proc.stdout is not None
        ready_line = proc.stdout.readline().strip()
        if not ready_line:
            proc.terminate()
            raise RuntimeError("FAISS Worker 启动失败")
        ready_info = json.loads(ready_line)
        if not ready_info.get("ready"):
            proc.terminate()
            raise RuntimeError(f"FAISS Worker 初始化异常: {ready_info}")
        self._worker_proc = proc
        return proc

    def _call_worker(self, req: Dict[str, Any]) -> Dict[str, Any]:
        with self._worker_lock:
            proc = self._ensure_worker()
            assert proc.stdin is not None and proc.stdout is not None
            proc.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
            proc.stdin.flush()
            resp_line = proc.stdout.readline().strip()
            if not resp_line:
                self._worker_proc = None
                raise RuntimeError("FAISS Worker 连接意外中断")
            return json.loads(resp_line)

    def warmup(self) -> None:
        """服务启动时预热模型与索引，避免首次检索阻塞。"""
        if HAS_LOCAL_FAISS:
            self.ensure_loaded()
            _ = self.model
        else:
            with self._worker_lock:
                self._ensure_worker()

    def build_index(self) -> Dict[str, Any]:
        if not HAS_LOCAL_FAISS:
            return self._call_worker({"action": "build"})

        txt_files = sorted(self.knowledge_dir.glob("*.txt"))
        if not txt_files:
            raise FileNotFoundError(f"知识库目录为空: {self.knowledge_dir}")

        all_chunks: List[Dict[str, str]] = []
        for path in txt_files:
            all_chunks.extend(split_knowledge_document(path))

        embeddings = self.model.encode([c["text"] for c in all_chunks], normalize_embeddings=True, show_progress_bar=False)
        vectors = np.array(embeddings, dtype=np.float32)

        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        _safe_write_index(index, self.index_path)
        self.meta_path.write_text(json.dumps(all_chunks, ensure_ascii=False, indent=2), encoding="utf-8")

        self.index = index
        self.chunks = all_chunks
        return {"documents": len(txt_files), "chunks": len(all_chunks), "dimension": vectors.shape[1]}

    def ensure_loaded(self) -> None:
        if self.index is not None and self.chunks:
            return
        if self.index_path.exists() and self.meta_path.exists():
            self.index = _safe_read_index(self.index_path)
            self.chunks = json.loads(self.meta_path.read_text(encoding="utf-8"))
        else:
            self.build_index()

    def search(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        if not HAS_LOCAL_FAISS:
            return self._call_worker({"action": "search", "query": query, "top_k": top_k})["hits"]

        self.ensure_loaded()
        q_vec = self.model.encode([query], normalize_embeddings=True, show_progress_bar=False)
        q_vec = np.array(q_vec, dtype=np.float32)
        scores, indices = self.index.search(q_vec, min(top_k, len(self.chunks)))
        results: List[Dict[str, Any]] = []
        for score, idx in zip(scores[0], indices[0]):
            if 0 <= idx < len(self.chunks):
                item = self.chunks[idx]
                results.append(
                    {
                        "score": round(float(score), 4),
                        "source": item["source"],
                        "category": item["category"],
                        "text": item["text"],
                    }
                )
        return results


def _cli() -> None:
    if sys.platform == "win32":
        try:
            sys.stdin.reconfigure(encoding="utf-8")
            sys.stdout.reconfigure(encoding="utf-8")
            sys.stderr.reconfigure(encoding="utf-8")
        except Exception:
            pass

    parser = argparse.ArgumentParser()
    parser.add_argument("--action", choices=["build", "search", "worker"], default="build")
    parser.add_argument("--query", default="")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--knowledge-dir", default=str(KNOWLEDGE_DIR))
    parser.add_argument("--index-path", default=str(FAISS_INDEX_PATH))
    parser.add_argument("--meta-path", default=str(CHUNKS_META_PATH))
    parser.add_argument("--model-path", default=EMBEDDING_MODEL_PATH)
    args = parser.parse_args()

    kb = FaissKnowledgeBase(
        knowledge_dir=Path(args.knowledge_dir),
        index_path=Path(args.index_path),
        meta_path=Path(args.meta_path),
        model_path=args.model_path,
    )
    if args.action == "build":
        print(json.dumps(kb.build_index(), ensure_ascii=False))
    elif args.action == "search":
        print(json.dumps({"hits": kb.search(args.query, top_k=args.top_k)}, ensure_ascii=False))
    else:
        kb.ensure_loaded()
        _ = kb.model
        print(json.dumps({"ready": True}), flush=True)
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            req = json.loads(line)
            if req.get("action") == "build":
                print(json.dumps(kb.build_index(), ensure_ascii=False), flush=True)
            else:
                hits = kb.search(req.get("query", ""), top_k=int(req.get("top_k", 3)))
                print(json.dumps({"hits": hits}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    _cli()
