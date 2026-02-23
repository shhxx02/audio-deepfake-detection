
import os
import torch
import librosa
import numpy as np
from torch.utils.data import Dataset, DataLoader
import random

class PartialSpoofDataset(Dataset):
    def __init__(self, split="train", max_length=64000, selected_files=None):
        self.base = "/content/drive/MyDrive/AudioDeepfake/data/database"
        self.split = split
        self.sample_rate = 16000
        self.max_length = max_length
        self.audio_dir = f"{self.base}/{split}/con_wav"
        self.utterance_labels = self.load_protocol()
        self.seg_labels_40ms = np.load(
            f"{self.base}/segment_labels/{split}_seglab_0.04.npy",
            allow_pickle=True
        ).item()
        self.seg_labels_160ms = np.load(
            f"{self.base}/segment_labels/{split}_seglab_0.16.npy",
            allow_pickle=True
        ).item()

        if selected_files is not None:
            self.files = [
                f for f in selected_files
                if f in self.utterance_labels
                and f in self.seg_labels_40ms
                and f in self.seg_labels_160ms
                and os.path.exists(f"{self.audio_dir}/{f}.wav")
            ]
        else:
            self.files = [
                f for f in self.utterance_labels.keys()
                if f in self.seg_labels_40ms
                and f in self.seg_labels_160ms
                and os.path.exists(f"{self.audio_dir}/{f}.wav")
            ]

        print(f"{split} set — {len(self.files)} files loaded")

    def load_protocol(self):
        protocol_path = (
            f"{self.base}/protocols/PartialSpoof_LA_cm_protocols/"
            f"PartialSpoof.LA.cm.{self.split}.trl.txt"
        )
        labels = {}
        with open(protocol_path, "r") as f:
            for line in f:
                parts = line.strip().split()
                filename = parts[1]
                label = 1 if parts[-1] == "bonafide" else 0
                labels[filename] = label
        return labels

    def load_audio(self, filename):
        path = f"{self.audio_dir}/{filename}.wav"
        waveform, _ = librosa.load(path, sr=self.sample_rate)
        if len(waveform) < self.max_length:
            waveform = np.pad(waveform, (0, self.max_length - len(waveform)))
        else:
            waveform = waveform[:self.max_length]
        return torch.FloatTensor(waveform)

    def process_seg_label(self, label_array, max_frames):
        labels = np.array([int(x) for x in label_array])
        if len(labels) < max_frames:
            labels = np.pad(labels, (0, max_frames - len(labels)))
        else:
            labels = labels[:max_frames]
        return torch.LongTensor(labels)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        filename = self.files[idx]
        waveform = self.load_audio(filename)
        utt_label = self.utterance_labels[filename]
        seg_40ms = self.process_seg_label(self.seg_labels_40ms[filename], 100)
        seg_160ms = self.process_seg_label(self.seg_labels_160ms[filename], 25)
        return {
            "waveform": waveform,
            "utterance_label": torch.tensor(utt_label, dtype=torch.long),
            "seg_label_40ms": seg_40ms,
            "seg_label_160ms": seg_160ms,
            "filename": filename
        }


def get_dataloaders(batch_size=8):
    random.seed(42)

    # Create train subset — balanced 500 spoof + 500 bonafide
    full_train = PartialSpoofDataset(split="train")
    spoof_files    = [f for f, l in full_train.utterance_labels.items() if l == 0]
    bonafide_files = [f for f, l in full_train.utterance_labels.items() if l == 1]
    selected_train = random.sample(spoof_files, 500) + random.sample(bonafide_files, 500)
    random.shuffle(selected_train)

    train_dataset = PartialSpoofDataset(split="train", selected_files=selected_train)
    dev_dataset   = PartialSpoofDataset(split="dev")
    eval_dataset  = PartialSpoofDataset(split="eval")

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    dev_loader   = DataLoader(dev_dataset,   batch_size=batch_size, shuffle=False)
    eval_loader  = DataLoader(eval_dataset,  batch_size=batch_size, shuffle=False)

    return train_loader, dev_loader, eval_loader
