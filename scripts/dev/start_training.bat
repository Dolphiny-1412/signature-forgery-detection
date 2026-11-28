@echo off
title AI Signature Verification - Training

echo ========================================
echo AI Signature Verification - Training
echo ========================================
echo.

echo Starting training with full dataset...
echo Dataset: 23,206+ signature pairs
echo.

python train_full_dataset.py --epochs 30 --batch_size 16 --lr 0.001

echo.
echo Training completed!
echo Check the checkpoints folder for the trained model.
echo.
pause
