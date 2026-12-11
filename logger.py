from torch.utils.tensorboard import SummaryWriter
from pathlib import Path
from runtime import output_path

class Logger(object):
    """
    这是一个使用现代 PyTorch 官方 TensorBoard 库的替代方案。
    它保留了原作者定义的接口，所以你不需要去修改 solver.py 里的任何代码！
    """
    def __init__(self, log_dir):
        log_dir = output_path(__file__, log_dir)
        for old_event in Path(log_dir).glob('events.out.tfevents.*'):
            old_event.unlink()

        self.writer = SummaryWriter(log_dir)

    def scalar_summary(self, tag, value, step):

        self.writer.add_scalar(tag, value, step)

    def flush(self):
        """Force buffered TensorBoard events to disk."""
        self.writer.flush()

    def close(self):
        """Flush and close the event writer."""
        self.writer.flush()
        self.writer.close()
