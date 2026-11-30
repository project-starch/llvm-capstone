/* pg-trap-shims.c (nested lane, 2026-11-30): the harness object of Table 3's PostgreSQL on B5b-2's trap route, linked
 * into both arms (build-pg-t3.sh's PG_HARNESS_SHIM). Image set 10's native-route shims (pg-native-shims.c, included
 * verbatim below) plus what the trap route does not serve and a single-user backend needs:
 *
 *  - an anonymous MAP_SHARED mapping. The trap kernel maps only MAP_PRIVATE|MAP_ANONYMOUS for a domain
 *    (fpga-final arch/riscv/mm/sublet-blocks.c:309-312, EOPNOTSUPP otherwise): twin-g3 stopped at
 *    "could not map anonymous shared memory: Not supported". A standalone backend is one process, so a
 *    private anonymous mapping is the same memory; pgt_mmap() passes such a request on as MAP_PRIVATE.
 *  - System V shared memory (the data-directory interlock segment and dynamic_shared_memory_type=sysv): shmget,
 *    shmat, shmdt and shmctl are not in the trap route's call table (sublet/bind-core.c), so ENOSYS. They are
 *    served here from the process's own heap, with the semantics of the runtime's level0 emulation
 *    (ports/musl-capstone/runtime/mmap_shm_level0.c, which the native route links): a segment is a zeroed
 *    page-aligned block with an id, IPC_PRIVATE or a key, IPC_CREAT/IPC_EXCL, IPC_STAT and IPC_RMID (freed when its
 *    last attachment goes), shmat at an address refused.
 *
 * None of this is on the query path. The trap SDK's runtime defines mmap and the four shm calls strongly in one member
 * (runtime/virtual/mapping.c, whose shm* answer ENOSYS) and capstone-cc refuses --allow-multiple-definition, so these
 * are pgt_* functions and the harness patch (pg-17.5-trap-route-harness.patch) points the only two files that call
 * them, port/sysv_shmem.c and storage/ipc/dsm_impl.c, at them by #define after their includes. */
#include "<hdd>/capstone/nested/pg/harness-src/pg-native-shims.c"

#include <errno.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ipc.h>
#include <sys/mman.h>
#include <sys/shm.h>
#include <sys/types.h>

void *pgt_mmap(void *start, size_t len, int prot, int flags, int fd, off_t off)
{
	if ((flags & MAP_ANONYMOUS) && (flags & MAP_TYPE) == MAP_SHARED)
		flags = (flags & ~MAP_TYPE) | MAP_PRIVATE;
	return mmap(start, len, prot, flags, fd, off);
}

#define PGT_MAX_SEGS 16
#define PGT_PAGE 4096UL
struct pgt_seg { key_t key; void *base; size_t len; int nattch, used, removed; };
static struct pgt_seg segs[PGT_MAX_SEGS];

static struct pgt_seg *seg_of(int id)
{
	if (id < 1 || id > PGT_MAX_SEGS || !segs[id - 1].used)
		return 0;
	return &segs[id - 1];
}

static void seg_drop(struct pgt_seg *s)
{
	free(s->base);
	memset(s, 0, sizeof *s);
}

int pgt_shmget(key_t key, size_t size, int flag)
{
	int i;
	if (key != IPC_PRIVATE) {
		for (i = 0; i < PGT_MAX_SEGS; i++) {
			struct pgt_seg *s = &segs[i];
			if (!s->used || s->removed || s->key != key)
				continue;
			if ((flag & IPC_CREAT) && (flag & IPC_EXCL)) { errno = EEXIST; return -1; }
			if (size > s->len) { errno = EINVAL; return -1; }
			return i + 1;
		}
		if (!(flag & IPC_CREAT)) { errno = ENOENT; return -1; }
	}
	if (size == 0) { errno = EINVAL; return -1; }
	for (i = 0; i < PGT_MAX_SEGS && segs[i].used; i++)
		;
	if (i == PGT_MAX_SEGS) { errno = ENOSPC; return -1; }
	size_t len = (size + PGT_PAGE - 1) & ~(PGT_PAGE - 1);
	void *base = aligned_alloc(PGT_PAGE, len);
	if (!base) { errno = ENOMEM; return -1; }
	memset(base, 0, len);
	segs[i] = (struct pgt_seg){ .key = key, .base = base, .len = size, .used = 1 };
	return i + 1;
}

void *pgt_shmat(int id, const void *addr, int flag)
{
	(void)flag;
	struct pgt_seg *s = seg_of(id);
	if (!s || addr) { errno = EINVAL; return (void *)-1; }
	s->nattch++;
	return s->base;
}

int pgt_shmdt(const void *addr)
{
	for (int i = 0; i < PGT_MAX_SEGS; i++) {
		struct pgt_seg *s = &segs[i];
		if (!s->used || s->base != addr)
			continue;
		if (s->nattch)
			s->nattch--;
		if (s->removed && s->nattch == 0)
			seg_drop(s);
		return 0;
	}
	errno = EINVAL;
	return -1;
}

int pgt_shmctl(int id, int cmd, struct shmid_ds *buf)
{
	struct pgt_seg *s = seg_of(id);
	if (!s) { errno = EINVAL; return -1; }
	if (cmd == IPC_STAT) {
		if (!buf) { errno = EFAULT; return -1; }
		memset(buf, 0, sizeof *buf);
		buf->shm_segsz = s->len;
		buf->shm_nattch = s->nattch;
		return 0;
	}
	if (cmd == IPC_RMID) {
		s->removed = 1;
		if (s->nattch == 0)
			seg_drop(s);
		return 0;
	}
	errno = EINVAL;
	return -1;
}
