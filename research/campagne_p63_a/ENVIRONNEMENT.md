# P63-A · environnement CPU utilisé

PyTorch **2.9.1+cpu** est installé dans `.venv-p63-a`, sous Python 3.12.13. Les versions exactes sont dans [requirements_cpu.txt](requirements_cpu.txt). La distribution provient de l’index officiel PyTorch. La licence du paquet est **BSD-3-Clause**, vérifiée dans ses métadonnées et dans la [licence officielle](https://github.com/pytorch/pytorch/blob/v2.9.1/LICENSE).

La machine dispose de 22 processeurs logiques. Le pilote restreint son affinité à 11 et PyTorch utilise quatre threads. Le test de tenseur CPU a réussi. Aucune installation NVIDIA ni modification de `.venv-windows` n’a été effectuée.

Le téléchargement CUDA a été suspendu à la demande de l’utilisateur. Les fragments restent dans `.venv-p63-a/wheel_parts_1m` et `.venv-p63-a/wheel_parts`. Le premier dossier contient 208 fragments de 1 Mio complets et 47 fragments incomplets. Le second contient 16 fragments du premier essai. La roue complète n’a pas été vérifiée ni installée. Une reprise éventuelle devra vérifier le SHA-256 final.

La RTX 4050 a été détectée par `nvidia-smi` avec 6 141 Mio de VRAM. Aucun calcul CUDA n’a été lancé. L’installation CPU suit la demande la plus récente.
