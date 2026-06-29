import torch

def mc_dropout_predict(model, x, n=8):
    model.train()
    preds = []
    with torch.no_grad():
        for _ in range(n):
            preds.append(model(x))
    stack = torch.stack(preds)
    mean = stack.mean(0)
    std = stack.std(0)
    return mean, std
