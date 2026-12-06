# systemd

单元文件假设仓库安装在 `/opt/homelab-cdna2`，环境文件在 `/etc/homelab-cdna2/vllm-qwen4.env`。按实际环境修改。

```bash
sudo mkdir -p /etc/homelab-cdna2
sudo cp configs/systemd/vllm-qwen4.env.example /etc/homelab-cdna2/vllm-qwen4.env
sudo editor /etc/homelab-cdna2/vllm-qwen4.env
sudo editor configs/systemd/vllm-qwen4.service   # User、RequiresMountsFor、路径
sudo cp configs/systemd/vllm-qwen4.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now vllm-qwen4
journalctl -u vllm-qwen4 -f
```

环境文件里的路径必须写绝对路径。`EnvironmentFile` 不做 shell 展开，`${HOME}` 会按字面值传进去。
