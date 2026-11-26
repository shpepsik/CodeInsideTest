from torch.utils.tensorboard import SummaryWriter

class ExperimentLogger:
    def __init__(self, folder):
        self.writer = SummaryWriter(str(folder))

    def epoch(self, trainer):
        step = trainer.epoch + 1
        values = dict(trainer.label_loss_items(trainer.tloss, prefix='train'))
        values.update(trainer.metrics)
        values.update(trainer.lr)
        for name, value in values.items():
            self.writer.add_scalar(name, float(value), step)
        self.writer.flush()

    def close(self):
        self.writer.flush()
        self.writer.close()
