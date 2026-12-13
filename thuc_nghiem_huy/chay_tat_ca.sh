#!/bin/bash
# Chạy cột GBM của mọi hàng, 3 hàng đợi song song. Log ở thuc_nghiem_huy/log/.
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
python thuc_nghiem_huy/chay_gbm.py V2 L1 Z1 P1 P2 P3 P4 P5 --threads 6 > thuc_nghiem_huy/log/q1.log 2>&1 &
sleep 60
python thuc_nghiem_huy/chay_gbm.py O1 O2 O3 O4 O5 F1 F2 --threads 6 > thuc_nghiem_huy/log/q2.log 2>&1 &
sleep 60
python thuc_nghiem_huy/chay_gbm.py T1 T2 N1 N2 S1 S2 S3 --threads 6 > thuc_nghiem_huy/log/q3.log 2>&1 &
wait
