Test set: 824 recordings

| Method | PESQ (WB) | STOI | SI-SDR (dB) |
|---|---|---|---|
| Noisy input | 1.97 | 0.921 | 8.4 |
| Wiener filter (realtime-audio-dsp) | 2.43 | 0.910 | 15.5 |
| GRU mask (this project) | 2.68 | 0.935 | 17.1 |
