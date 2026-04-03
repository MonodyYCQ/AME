#!/bin/bash
cd /opt/AME/AME
tar czf /opt/AME_upload.tar.gz \
    --exclude='dinov2-large' \
    --exclude='checkpoints' \
    --exclude='__pycache__' \
    --exclude='.ipynb_checkpoints' \
    --exclude='.git' \
    --exclude='*.pyc' \
    -C /opt/AME/AME .
echo "Done: /opt/AME_upload.tar.gz"
ls -lh /opt/AME_upload.tar.gz
