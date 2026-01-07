import os
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from utils import device, set_seed, evaluate


# ---------- OLS base loss ----------

class OLSWithCELoss(nn.Module):
    def __init__(self, num_classes, device="cuda", alpha=0.5):
        super().__init__()
        self.num_classes = num_classes
        self.device = device
        self.alpha = alpha

        self.soft_labels = torch.full(
            (num_classes, num_classes),
            1.0 / num_classes,
            device=self.device,
        )

        self.epoch_soft_label_accum = torch.zeros(
            num_classes, num_classes, device=self.device
        )
        self.epoch_counts_accum = torch.zeros(num_classes, device=self.device)

    def reset_epoch_accum(self):
        self.epoch_soft_label_accum.zero_()
        self.epoch_counts_accum.zero_()

    def finalize_epoch_soft_labels(self):
        valid_mask = self.epoch_counts_accum > 0
        if valid_mask.any():
            updated = (
                self.epoch_soft_label_accum[valid_mask]
                / self.epoch_counts_accum[valid_mask].unsqueeze(1)
            )
            updated = updated / updated.sum(dim=1, keepdim=True)
            self.soft_labels[valid_mask] = updated

    def forward(self, logits, targets):
        probs = F.softmax(logits, dim=1)
        preds = probs.argmax(dim=1)
        correct_mask = preds.eq(targets)

        with torch.no_grad():
            if correct_mask.any():
                correct_probs = probs[correct_mask]
                correct_targets = targets[correct_mask]

                self.epoch_soft_label_accum.index_add_(
                    0, correct_targets, correct_probs
                )
                self.epoch_counts_accum.index_add_(
                    0,
                    correct_targets,
                    torch.ones_like(correct_targets, dtype=torch.float, device=self.device),
                )

        ce_loss = F.cross_entropy(logits, targets)

        dynamic_soft_targets = self.soft_labels[targets]
        log_probs = F.log_softmax(logits, dim=1)
        ols_loss = -(dynamic_soft_targets * log_probs).sum(dim=1).mean()

        total_loss = self.alpha * ce_loss + (1.0 - self.alpha) * ols_loss
        return total_loss


# ---------- CE ----------

def train_ce(args, model_builder, train_loader, test_loader, num_classes: int):
    os.makedirs(args.save_dir, exist_ok=True)

    for repeat_idx in range(args.repeats):
        set_seed(args.seed + repeat_idx)
        model = model_builder().to(device)

        optimizer = optim.SGD(
            model.parameters(),
            lr=args.lr,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs, eta_min=1e-6
        )
        criterion = nn.CrossEntropyLoss()

        pbar = tqdm(
            range(args.epochs),
            ncols=150,
            bar_format="{l_bar}{bar} | ETA: {remaining} | {postfix}",
            leave=True,
        )

        for epoch in pbar:
            model.train()
            running_loss = 0.0

            for images, labels in train_loader:
                images, labels = images.to(device), labels.to(device)

                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                running_loss += loss.item()

            scheduler.step()
            avg_loss = running_loss / len(train_loader)
            test_acc = evaluate(model, test_loader)

            pbar.set_description(
                f"[CE] Repeat {repeat_idx+1}/{args.repeats} Epoch {epoch+1}/{args.epochs}"
            )
            pbar.set_postfix(
                avg_loss=f"{avg_loss:.3f}",
                test_acc=f"{test_acc:.2f}%",
            )

        model_name = f"{args.model}_{args.dataset}_CE_repeat{repeat_idx}_m1.pth"
        save_path = os.path.join(args.save_dir, model_name)
        torch.save(model.state_dict(), save_path)
        print(f"Saved: {save_path}")


# ---------- OLS (single model) ----------

def train_ols(args, model_builder, train_loader, test_loader, num_classes: int):
    os.makedirs(args.save_dir, exist_ok=True)

    for repeat_idx in range(args.repeats):
        set_seed(args.seed + repeat_idx)
        model = model_builder().to(device)

        optimizer = optim.SGD(
            model.parameters(),
            lr=args.lr,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs, eta_min=1e-6
        )
        criterion = OLSWithCELoss(num_classes=num_classes, device=device, alpha=0.5)

        pbar = tqdm(
            range(args.epochs),
            ncols=150,
            bar_format="{l_bar}{bar} | ETA: {remaining} | {postfix}",
            leave=True,
        )

        for epoch in pbar:
            model.train()
            criterion.reset_epoch_accum()
            running_loss = 0.0

            for images, labels in train_loader:
                images, labels = images.to(device), labels.to(device)

                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                running_loss += loss.item()

            criterion.finalize_epoch_soft_labels()
            scheduler.step()
            avg_loss = running_loss / len(train_loader)
            test_acc = evaluate(model, test_loader)

            pbar.set_description(
                f"[OLS] Repeat {repeat_idx+1}/{args.repeats} Epoch {epoch+1}/{args.epochs}"
            )
            pbar.set_postfix(
                avg_loss=f"{avg_loss:.3f}",
                test_acc=f"{test_acc:.2f}%",
            )

        model_name = f"{args.model}_{args.dataset}_OLS_repeat{repeat_idx}_m1.pth"
        save_path = os.path.join(args.save_dir, model_name)
        torch.save(model.state_dict(), save_path)
        print(f"Saved: {save_path}")


# ---------- DML (2-model) ----------

def train_dml(args, model_builder, train_loader, test_loader, num_classes: int):
    os.makedirs(args.save_dir, exist_ok=True)

    alpha = 1.0
    T = 1.0

    for repeat_idx in range(args.repeats):
        set_seed(args.seed + repeat_idx)

        s1 = model_builder().to(device)
        s2 = model_builder().to(device)

        opt1 = optim.SGD(
            s1.parameters(),
            lr=args.lr,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
        )
        opt2 = optim.SGD(
            s2.parameters(),
            lr=args.lr,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
        )

        sch1 = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt1, T_max=args.epochs, eta_min=1e-6
        )
        sch2 = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt2, T_max=args.epochs, eta_min=1e-6
        )

        ce = nn.CrossEntropyLoss()
        kl = nn.KLDivLoss(reduction="batchmean")

        pbar = tqdm(
            range(args.epochs),
            ncols=160,
            bar_format="{l_bar}{bar} | ETA: {remaining} | {postfix}",
            leave=True,
        )

        for epoch in pbar:
            s1.train()
            s2.train()
            running1 = 0.0
            running2 = 0.0

            for images, labels in train_loader:
                images, labels = images.to(device), labels.to(device)

                logits1 = s1(images)
                logits2 = s2(images)

                ce1 = ce(logits1, labels)
                ce2 = ce(logits2, labels)

                logp1_T = F.log_softmax(logits1 / T, dim=1)
                logp2_T = F.log_softmax(logits2 / T, dim=1)
                p1_T_det = F.softmax(logits1 / T, dim=1).detach()
                p2_T_det = F.softmax(logits2 / T, dim=1).detach()

                kd12 = kl(logp1_T, p2_T_det) * (T * T)
                kd21 = kl(logp2_T, p1_T_det) * (T * T)

                loss1 = ce1 + alpha * kd12
                loss2 = ce2 + alpha * kd21

                opt1.zero_grad()
                opt2.zero_grad()
                loss1.backward()
                loss2.backward()
                opt1.step()
                opt2.step()

                running1 += loss1.item()
                running2 += loss2.item()

            sch1.step()
            sch2.step()

            avg1 = running1 / len(train_loader)
            avg2 = running2 / len(train_loader)
            acc1 = evaluate(s1, test_loader)
            acc2 = evaluate(s2, test_loader)

            pbar.set_description(
                f"[DML] Repeat {repeat_idx+1}/{args.repeats} Epoch {epoch+1}/{args.epochs}"
            )
            pbar.set_postfix(
                loss1=f"{avg1:.3f}",
                loss2=f"{avg2:.3f}",
                acc1=f"{acc1:.2f}%",
                acc2=f"{acc2:.2f}%",
            )

        save_path1 = os.path.join(
            args.save_dir, f"{args.model}_{args.dataset}_DML_repeat{repeat_idx}_m1.pth"
        )
        save_path2 = os.path.join(
            args.save_dir, f"{args.model}_{args.dataset}_DML_repeat{repeat_idx}_m2.pth"
        )
        torch.save(s1.state_dict(), save_path1)
        torch.save(s2.state_dict(), save_path2)
        print(f"Saved: {save_path1}")
        print(f"Saved: {save_path2}")


# ---------- SML (2-model, DML + OLS each) ----------

def train_sml(args, model_builder, train_loader, test_loader, num_classes: int):
    os.makedirs(args.save_dir, exist_ok=True)

    alpha = 1.0
    T = 1.0

    for repeat_idx in range(args.repeats):
        set_seed(args.seed + repeat_idx)

        s1 = model_builder().to(device)
        s2 = model_builder().to(device)

        opt1 = optim.SGD(
            s1.parameters(),
            lr=args.lr,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
        )
        opt2 = optim.SGD(
            s2.parameters(),
            lr=args.lr,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
        )

        sch1 = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt1, T_max=args.epochs, eta_min=1e-6
        )
        sch2 = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt2, T_max=args.epochs, eta_min=1e-6
        )

        ols1 = OLSWithCELoss(num_classes=num_classes, device=device, alpha=0.5)
        ols2 = OLSWithCELoss(num_classes=num_classes, device=device, alpha=0.5)
        kl = nn.KLDivLoss(reduction="batchmean")

        pbar = tqdm(
            range(args.epochs),
            ncols=160,
            bar_format="{l_bar}{bar} | ETA: {remaining} | {postfix}",
            leave=True,
        )

        for epoch in pbar:
            s1.train()
            s2.train()
            ols1.reset_epoch_accum()
            ols2.reset_epoch_accum()

            running1 = 0.0
            running2 = 0.0

            for images, labels in train_loader:
                images, labels = images.to(device), labels.to(device)

                logits1 = s1(images)
                logits2 = s2(images)

                base1 = ols1(logits1, labels)
                base2 = ols2(logits2, labels)

                logp1_T = F.log_softmax(logits1 / T, dim=1)
                logp2_T = F.log_softmax(logits2 / T, dim=1)
                p1_T_det = F.softmax(logits1 / T, dim=1).detach()
                p2_T_det = F.softmax(logits2 / T, dim=1).detach()

                kd12 = kl(logp1_T, p2_T_det) * (T * T)
                kd21 = kl(logp2_T, p1_T_det) * (T * T)

                loss1 = base1 + alpha * kd12
                loss2 = base2 + alpha * kd21

                opt1.zero_grad()
                opt2.zero_grad()
                loss1.backward()
                loss2.backward()
                opt1.step()
                opt2.step()

                running1 += loss1.item()
                running2 += loss2.item()

            ols1.finalize_epoch_soft_labels()
            ols2.finalize_epoch_soft_labels()
            sch1.step()
            sch2.step()

            avg1 = running1 / len(train_loader)
            avg2 = running2 / len(train_loader)
            acc1 = evaluate(s1, test_loader)
            acc2 = evaluate(s2, test_loader)

            pbar.set_description(
                f"[SML] Repeat {repeat_idx+1}/{args.repeats} Epoch {epoch+1}/{args.epochs}"
            )
            pbar.set_postfix(
                loss1=f"{avg1:.3f}",
                loss2=f"{avg2:.3f}",
                acc1=f"{acc1:.2f}%",
                acc2=f"{acc2:.2f}%",
            )

        save_path1 = os.path.join(
            args.save_dir, f"{args.model}_{args.dataset}_SML_repeat{repeat_idx}_m1.pth"
        )
        save_path2 = os.path.join(
            args.save_dir, f"{args.model}_{args.dataset}_SML_repeat{repeat_idx}_m2.pth"
        )
        torch.save(s1.state_dict(), save_path1)
        torch.save(s2.state_dict(), save_path2)
        print(f"Saved: {save_path1}")
        print(f"Saved: {save_path2}")


# ---------- CODIS (3-model, averaged teachers) ----------

def train_codis(args, model_builder, train_loader, test_loader, num_classes: int):
    os.makedirs(args.save_dir, exist_ok=True)

    alpha = 1.0
    T = 1.0

    kl = nn.KLDivLoss(reduction="batchmean")
    ce = nn.CrossEntropyLoss()

    for repeat_idx in range(args.repeats):
        set_seed(args.seed + repeat_idx)

        s1 = model_builder().to(device)
        s2 = model_builder().to(device)
        s3 = model_builder().to(device)

        opt1 = optim.SGD(
            s1.parameters(),
            lr=args.lr,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
        )
        opt2 = optim.SGD(
            s2.parameters(),
            lr=args.lr,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
        )
        opt3 = optim.SGD(
            s3.parameters(),
            lr=args.lr,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
        )

        sch1 = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt1, T_max=args.epochs, eta_min=1e-6
        )
        sch2 = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt2, T_max=args.epochs, eta_min=1e-6
        )
        sch3 = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt3, T_max=args.epochs, eta_min=1e-6
        )

        pbar = tqdm(
            range(args.epochs),
            ncols=180,
            bar_format="{l_bar}{bar} | ETA: {remaining} | {postfix}",
            leave=True,
        )

        for epoch in pbar:
            s1.train()
            s2.train()
            s3.train()

            r1 = r2 = r3 = 0.0

            for images, labels in train_loader:
                images, labels = images.to(device), labels.to(device)

                z1 = s1(images)
                z2 = s2(images)
                z3 = s3(images)

                ce1 = ce(z1, labels)
                ce2 = ce(z2, labels)
                ce3 = ce(z3, labels)

                p1_T = F.softmax(z1 / T, dim=1)
                p2_T = F.softmax(z2 / T, dim=1)
                p3_T = F.softmax(z3 / T, dim=1)

                avg_23 = ((p2_T + p3_T) / 2.0).detach()
                avg_13 = ((p1_T + p3_T) / 2.0).detach()
                avg_12 = ((p1_T + p2_T) / 2.0).detach()

                log_p1_T = F.log_softmax(z1 / T, dim=1)
                log_p2_T = F.log_softmax(z2 / T, dim=1)
                log_p3_T = F.log_softmax(z3 / T, dim=1)

                kd1 = kl(log_p1_T, avg_23) * (T * T)
                kd2 = kl(log_p2_T, avg_13) * (T * T)
                kd3 = kl(log_p3_T, avg_12) * (T * T)

                loss1 = ce1 + alpha * kd1
                loss2 = ce2 + alpha * kd2
                loss3 = ce3 + alpha * kd3

                opt1.zero_grad()
                opt2.zero_grad()
                opt3.zero_grad()
                loss1.backward()
                loss2.backward()
                loss3.backward()
                opt1.step()
                opt2.step()
                opt3.step()

                r1 += loss1.item()
                r2 += loss2.item()
                r3 += loss3.item()

            sch1.step()
            sch2.step()
            sch3.step()

            avg1 = r1 / len(train_loader)
            avg2 = r2 / len(train_loader)
            avg3 = r3 / len(train_loader)
            acc1 = evaluate(s1, test_loader)
            acc2 = evaluate(s2, test_loader)
            acc3 = evaluate(s3, test_loader)

            pbar.set_description(
                f"[CODIS] Repeat {repeat_idx+1}/{args.repeats} Epoch {epoch+1}/{args.epochs}"
            )
            pbar.set_postfix(
                L1=f"{avg1:.3f}",
                L2=f"{avg2:.3f}",
                L3=f"{avg3:.3f}",
                A1=f"{acc1:.2f}%",
                A2=f"{acc2:.2f}%",
                A3=f"{acc3:.2f}%",
            )

        base = f"{args.model}_{args.dataset}_CODIS_repeat{repeat_idx}"
        paths = [
            os.path.join(args.save_dir, base + "_m1.pth"),
            os.path.join(args.save_dir, base + "_m2.pth"),
            os.path.join(args.save_dir, base + "_m3.pth"),
        ]
        torch.save(s1.state_dict(), paths[0])
        torch.save(s2.state_dict(), paths[1])
        torch.save(s3.state_dict(), paths[2])
        for p in paths:
            print(f"Saved: {p}")


# ---------- KDCL (3-model, MinLogit teacher) ----------

def kdcl_minlogit_teacher(logits_list, labels, T=1.0):
    centered = []
    for z in logits_list:
        z_y = z.gather(1, labels.view(-1, 1))
        centered.append(z - z_y)

    Z = torch.stack(centered, dim=2)  # [B, C, M]
    zt = torch.min(Z, dim=2).values   # [B, C]
    teacher_probs = F.softmax(zt / T, dim=1)
    return teacher_probs.detach()


def train_kdcl(args, model_builder, train_loader, test_loader, num_classes: int):
    os.makedirs(args.save_dir, exist_ok=True)

    alpha = 1.0
    T = 1.0

    kl = nn.KLDivLoss(reduction="batchmean")
    ce = nn.CrossEntropyLoss()

    for repeat_idx in range(args.repeats):
        set_seed(args.seed + repeat_idx)

        s1 = model_builder().to(device)
        s2 = model_builder().to(device)
        s3 = model_builder().to(device)

        opt1 = optim.SGD(
            s1.parameters(),
            lr=args.lr,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
        )
        opt2 = optim.SGD(
            s2.parameters(),
            lr=args.lr,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
        )
        opt3 = optim.SGD(
            s3.parameters(),
            lr=args.lr,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
        )

        sch1 = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt1, T_max=args.epochs, eta_min=1e-6
        )
        sch2 = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt2, T_max=args.epochs, eta_min=1e-6
        )
        sch3 = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt3, T_max=args.epochs, eta_min=1e-6
        )

        pbar = tqdm(
            range(args.epochs),
            ncols=180,
            bar_format="{l_bar}{bar} | ETA: {remaining} | {postfix}",
            leave=True,
        )

        for epoch in pbar:
            s1.train()
            s2.train()
            s3.train()
            r1 = r2 = r3 = 0.0

            for images, labels in train_loader:
                images, labels = images.to(device), labels.to(device)

                z1 = s1(images)
                z2 = s2(images)
                z3 = s3(images)

                ce1 = ce(z1, labels)
                ce2 = ce(z2, labels)
                ce3 = ce(z3, labels)

                teacher_probs = kdcl_minlogit_teacher([z1, z2, z3], labels, T=T)

                log_p1_T = F.log_softmax(z1 / T, dim=1)
                log_p2_T = F.log_softmax(z2 / T, dim=1)
                log_p3_T = F.log_softmax(z3 / T, dim=1)

                kd1 = kl(log_p1_T, teacher_probs) * (T * T)
                kd2 = kl(log_p2_T, teacher_probs) * (T * T)
                kd3 = kl(log_p3_T, teacher_probs) * (T * T)

                loss1 = ce1 + alpha * kd1
                loss2 = ce2 + alpha * kd2
                loss3 = ce3 + alpha * kd3

                opt1.zero_grad()
                opt2.zero_grad()
                opt3.zero_grad()
                loss1.backward()
                loss2.backward()
                loss3.backward()
                opt1.step()
                opt2.step()
                opt3.step()

                r1 += loss1.item()
                r2 += loss2.item()
                r3 += loss3.item()

            sch1.step()
            sch2.step()
            sch3.step()

            avg1 = r1 / len(train_loader)
            avg2 = r2 / len(train_loader)
            avg3 = r3 / len(train_loader)
            acc1 = evaluate(s1, test_loader)
            acc2 = evaluate(s2, test_loader)
            acc3 = evaluate(s3, test_loader)

            pbar.set_description(
                f"[KDCL] Repeat {repeat_idx+1}/{args.repeats} Epoch {epoch+1}/{args.epochs}"
            )
            pbar.set_postfix(
                L1=f"{avg1:.3f}",
                L2=f"{avg2:.3f}",
                L3=f"{avg3:.3f}",
                A1=f"{acc1:.2f}%",
                A2=f"{acc2:.2f}%",
                A3=f"{acc3:.2f}%",
            )

        base = f"{args.model}_{args.dataset}_KDCL_repeat{repeat_idx}"
        paths = [
            os.path.join(args.save_dir, base + "_m1.pth"),
            os.path.join(args.save_dir, base + "_m2.pth"),
            os.path.join(args.save_dir, base + "_m3.pth"),
        ]
        torch.save(s1.state_dict(), paths[0])
        torch.save(s2.state_dict(), paths[1])
        torch.save(s3.state_dict(), paths[2])
        for p in paths:
            print(f"Saved: {p}")
