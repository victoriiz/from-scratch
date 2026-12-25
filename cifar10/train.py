# training and evaluation functions
import torch

def train_one_epoch(model, loader, loss_fn, optimizer, device):
    model.train()
    total_loss = torch.zeros((), device=device) # we change this from total_loss = 0.0 to specify scalar tensor that can be used for GPU accumlator
    correct = torch.zeros((), dtype=torch.long, device=device)
    total = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = loss_fn(logits, labels)
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.detach() * batch_size # we change from loss.item() to loss.detach to prevent unneccesary graph retention while keeping value on graph
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += batch_size

        avg_loss = total_loss.item() / total
        accuracy = correct.item() / total
        
    return avg_loss, accuracy

@torch.no_grad()
def evaluate(model, loader, loss_fn, device):
    model.eval()

    total_loss = 0.0
    correct, total = 0, 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        logits = model(images)
        loss = loss_fn(logits, labels)

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += batch_size

    return total_loss/total, correct/total
