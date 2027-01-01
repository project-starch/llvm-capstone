#!/bin/sh
# ucopy stage (runtime lane, 2027-01-02): the program is copied to a tmpfs and made 0755, as the SPEC stages do.
S=$(cd "$(dirname "$0")" && pwd)
mkdir -p /tmp/nt && { mountpoint -q /tmp/nt || mount -t tmpfs tmpfs /tmp/nt; } || exit 1
rm -rf /tmp/nt/b /tmp/nt/sr && mkdir -p /tmp/nt/b /tmp/nt/sr && cp "$S"/bin/ucopy /tmp/nt/b/ && chmod 755 /tmp/nt/b/ucopy || exit 1
cd /tmp/nt/sr && mkdir -m 0700 .capstone-tmp || exit 1
/tmp/nt/b/ucopy; echo "@@UCOPY-DONE rc=$?"; /tmp/nt/b/ucopy refusals; echo "@@UCOPY-REFUSALS rc=$?"
