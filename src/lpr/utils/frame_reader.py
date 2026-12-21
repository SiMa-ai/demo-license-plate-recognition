"""Decodes a video file in a child process into a shared-memory ring of BGR frames."""

from __future__ import annotations

import multiprocessing as mp
from multiprocessing import shared_memory

import numpy as np

SLOTS = 8


def _decode(path: str, shm_name: str, shape: tuple, loop: bool, free_slots, full_slots) -> None:
    import cv2

    cv2.setNumThreads(2)
    shm = shared_memory.SharedMemory(name=shm_name)
    ring = np.ndarray((SLOTS, *shape), np.uint8, buffer=shm.buf)
    capture = cv2.VideoCapture(path)
    while True:
        ok, frame = capture.read()
        if not ok and loop:
            capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = capture.read()
        if not ok or frame.shape != shape:
            full_slots.put(-1)
            return
        slot = free_slots.get()
        ring[slot] = frame
        full_slots.put(slot)


class FrameReader:
    def __init__(self, path: str, shape: tuple, loop: bool) -> None:
        context = mp.get_context("fork")
        self.shm = shared_memory.SharedMemory(create=True, size=SLOTS * int(np.prod(shape)))
        self.ring = np.ndarray((SLOTS, *shape), np.uint8, buffer=self.shm.buf)
        self.free_slots, self.full_slots = context.Queue(), context.Queue()
        for slot in range(SLOTS):
            self.free_slots.put(slot)
        self.process = context.Process(target=_decode, daemon=True,
                                       args=(path, self.shm.name, shape, loop, self.free_slots, self.full_slots))
        self.process.start()

    def read(self):
        slot = self.full_slots.get()
        if slot < 0:
            return None
        frame = self.ring[slot].copy()
        self.free_slots.put(slot)
        return frame

    def close(self) -> None:
        self.process.terminate()
        self.process.join()
        self.shm.close()
        self.shm.unlink()
