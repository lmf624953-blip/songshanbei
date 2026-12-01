"""Transfer CPU tensors over inherited anonymous process pipes."""

from multiprocessing.connection import Connection

import torch


class TensorPipe:
    def __init__(self, read_fd, write_fd):
        self.reader = Connection(read_fd, writable=False)
        self.writer = Connection(write_fd, readable=False)

    def poll(self, timeout):
        return self.reader.poll(timeout)

    def send(self, value):
        self.writer.send(value)

    def recv(self):
        return self.reader.recv()

    def send_tensor(self, tensor):
        self.send((tuple(tensor.shape), tensor.dtype))
        raw = tensor.contiguous().view(torch.uint8).numpy()
        self.writer.send_bytes(memoryview(raw).cast("B"))

    def recv_tensor(self):
        shape, dtype = self.recv()
        tensor = torch.empty(shape, dtype=dtype, device="cpu")
        raw = tensor.view(torch.uint8).numpy()
        size = self.reader.recv_bytes_into(memoryview(raw).cast("B"))
        if size != tensor.numel() * tensor.element_size():
            raise RuntimeError("Invalid VAE tensor byte count")
        return tensor

    def close(self):
        self.reader.close()
        self.writer.close()
