import numpy as np
import os
from tqdm import tqdm

class RunnerM():
    """
    This is an exmaple to train, evaluate, save, load the model. However, some of the function calling may not be correct 
    due to the different implementation of those models.
    """
    def __init__(self, model, optimizer, metric, loss_fn, batch_size=32, scheduler=None):
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.metric = metric
        self.scheduler = scheduler
        self.batch_size = batch_size

        self.train_scores = []
        self.dev_scores = []
        self.train_loss = []
        self.dev_loss = []

    def _set_train_mode(self):
        if hasattr(self.model, 'train'):
            self.model.train()

    def _set_eval_mode(self):
        if hasattr(self.model, 'eval'):
            self.model.eval()

    def train(self, train_set, dev_set, **kwargs):

        num_epochs = kwargs.get("num_epochs", 0)
        log_iters = kwargs.get("log_iters", 100)
        save_dir = kwargs.get("save_dir", "best_model")
        early_stopping_patience = kwargs.get("early_stopping_patience", None)
        eval_interval = kwargs.get("eval_interval", 1)
        experiment_title = kwargs.get("experiment_title", None)

        if not os.path.exists(save_dir):
            os.mkdir(save_dir)

        best_score = 0
        patience_counter = 0
        dev_score, dev_loss = 0.0, 0.0
        stopped_early = False

        train_desc = experiment_title if experiment_title else "Training"
        epoch_bar = tqdm(range(num_epochs), desc=train_desc, unit="epoch", position=1, leave=True)
        for epoch in epoch_bar:
            self._set_train_mode()
            X, y = train_set

            assert X.shape[0] == y.shape[0]

            idx = np.random.permutation(range(X.shape[0]))

            X = X[idx]
            y = y[idx]

            num_iters = int(X.shape[0] / self.batch_size)

            iter_bar = tqdm(
                range(num_iters + 1),
                desc=f"Epoch {epoch + 1}/{num_epochs}",
                leave=False,
                unit="batch",
                position=2,
            )
            for iteration in iter_bar:
                train_X = X[iteration * self.batch_size : (iteration+1) * self.batch_size]
                train_y = y[iteration * self.batch_size : (iteration+1) * self.batch_size]

                if train_X.shape[0] == 0:
                    continue

                logits = self.model(train_X)
                trn_loss = self.loss_fn(logits, train_y)
                self.train_loss.append(trn_loss)
                
                trn_score = self.metric(logits, train_y)
                self.train_scores.append(trn_score)

                self.loss_fn.backward()

                self.optimizer.step()
                if self.scheduler is not None:
                    self.scheduler.step()

                is_last_iter = iteration == num_iters
                if iteration % eval_interval == 0 or is_last_iter:
                    dev_score, dev_loss = self.evaluate(
                        dev_set,
                        desc=f"Validating (epoch {epoch + 1})",
                    )

                self.dev_scores.append(dev_score)
                self.dev_loss.append(dev_loss)

                iter_bar.set_postfix(
                    loss=f"{trn_loss:.3f}",
                    train=f"{trn_score:.3f}",
                    dev=f"{dev_score:.3f}",
                    best=f"{best_score:.3f}",
                )

                if (iteration) % log_iters == 0:
                    tqdm.write(
                        f"epoch {epoch + 1}/{num_epochs}, iter {iteration}/{num_iters} | "
                        f"train loss {trn_loss:.4f}, acc {trn_score:.4f} | "
                        f"dev loss {dev_loss:.4f}, acc {dev_score:.4f}"
                    )

            if dev_score > best_score:
                save_path = os.path.join(save_dir, 'best_model.pickle')
                self.save_model(save_path)
                tqdm.write(f"best accuracy updated: {best_score:.5f} --> {dev_score:.5f}")
                best_score = dev_score
                patience_counter = 0
            elif early_stopping_patience is not None:
                patience_counter += 1
                if patience_counter >= early_stopping_patience:
                    tqdm.write(f"Early stopping triggered at epoch {epoch + 1}.")
                    stopped_early = True
                    break

            epoch_bar.set_postfix(best_dev=f"{best_score:.3f}", last_dev=f"{dev_score:.3f}")

            if stopped_early:
                break

        epoch_bar.close()
        self.best_score = best_score

    def evaluate(self, data_set, desc="Validating"):
        self._set_eval_mode()
        X, y = data_set
        n = X.shape[0]
        eval_bs = max(self.batch_size * 8, 256)

        starts = list(range(0, n, eval_bs))
        show_progress = n >= 512
        iterator = tqdm(
            starts,
            desc=desc,
            leave=False,
            unit="batch",
            position=3,
        ) if show_progress else starts

        total_loss = 0.0
        total_correct = 0
        total_count = 0

        for start in iterator:
            Xb = X[start:start + eval_bs]
            yb = y[start:start + eval_bs]
            logits = self.model(Xb)
            batch_loss = self.loss_fn(logits, yb)
            bs = len(yb)
            total_loss += batch_loss * bs
            predict_label = np.argmax(logits, axis=-1)
            total_correct += (predict_label == yb).sum()
            total_count += bs

        score = total_correct / total_count
        loss = total_loss / total_count
        return score, loss
    
    def save_model(self, save_path):
        self.model.save_model(save_path)
