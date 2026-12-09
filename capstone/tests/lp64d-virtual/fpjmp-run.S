/* fpjmp-run.S (compiler lane, 2026-12-09): fpjmp_run(jmp_buf a0, const double want[12] a1, double got[12] a2,
 * double mid[12] a3, int sig a4). Loads want into fs0-fs11, calls setjmp (sig = 0) or sigsetjmp(buf, 1), and on the
 * first return zeroes fs0-fs11, stores them to mid (the clobber happened) and jumps back; on the second return
 * stores fs0-fs11 to got. In one function, so nothing between the load and the setjmp touches fs0-fs11. The
 * caller's fs0-fs11 are saved and restored around all of it. */
.text
.option push
.option arch, +d
.global fpjmp_run
.type fpjmp_run, @function
fpjmp_run:
	cincoffsetimm sp, sp, -192
	stc ra, 0(sp)
	stc s0, 16(sp)
	stc s1, 32(sp)
	stc s2, 48(sp)
	stc s3, 64(sp)
	stc s4, 80(sp)
	fsd fs0, 96(sp)
	fsd fs1, 104(sp)
	fsd fs2, 112(sp)
	fsd fs3, 120(sp)
	fsd fs4, 128(sp)
	fsd fs5, 136(sp)
	fsd fs6, 144(sp)
	fsd fs7, 152(sp)
	fsd fs8, 160(sp)
	fsd fs9, 168(sp)
	fsd fs10, 176(sp)
	fsd fs11, 184(sp)
	movc s0, a0
	movc s1, a1
	movc s2, a2
	movc s3, a3
	mv s4, a4
	fld fs0, 0(s1)
	fld fs1, 8(s1)
	fld fs2, 16(s1)
	fld fs3, 24(s1)
	fld fs4, 32(s1)
	fld fs5, 40(s1)
	fld fs6, 48(s1)
	fld fs7, 56(s1)
	fld fs8, 64(s1)
	fld fs9, 72(s1)
	fld fs10, 80(s1)
	fld fs11, 88(s1)
	movc a0, s0
	beqz s4, 1f
	li a1, 1
	call sigsetjmp
	j 2f
1:
	call setjmp
2:
	bnez a0, 3f
	fmv.d.x fs0, zero
	fmv.d.x fs1, zero
	fmv.d.x fs2, zero
	fmv.d.x fs3, zero
	fmv.d.x fs4, zero
	fmv.d.x fs5, zero
	fmv.d.x fs6, zero
	fmv.d.x fs7, zero
	fmv.d.x fs8, zero
	fmv.d.x fs9, zero
	fmv.d.x fs10, zero
	fmv.d.x fs11, zero
	fsd fs0, 0(s3)
	fsd fs1, 8(s3)
	fsd fs2, 16(s3)
	fsd fs3, 24(s3)
	fsd fs4, 32(s3)
	fsd fs5, 40(s3)
	fsd fs6, 48(s3)
	fsd fs7, 56(s3)
	fsd fs8, 64(s3)
	fsd fs9, 72(s3)
	fsd fs10, 80(s3)
	fsd fs11, 88(s3)
	movc a0, s0
	li a1, 1
	beqz s4, 4f
	call siglongjmp
4:
	call longjmp
3:
	fsd fs0, 0(s2)
	fsd fs1, 8(s2)
	fsd fs2, 16(s2)
	fsd fs3, 24(s2)
	fsd fs4, 32(s2)
	fsd fs5, 40(s2)
	fsd fs6, 48(s2)
	fsd fs7, 56(s2)
	fsd fs8, 64(s2)
	fsd fs9, 72(s2)
	fsd fs10, 80(s2)
	fsd fs11, 88(s2)
	fld fs0, 96(sp)
	fld fs1, 104(sp)
	fld fs2, 112(sp)
	fld fs3, 120(sp)
	fld fs4, 128(sp)
	fld fs5, 136(sp)
	fld fs6, 144(sp)
	fld fs7, 152(sp)
	fld fs8, 160(sp)
	fld fs9, 168(sp)
	fld fs10, 176(sp)
	fld fs11, 184(sp)
	ldc ra, 0(sp)
	ldc s0, 16(sp)
	ldc s1, 32(sp)
	ldc s2, 48(sp)
	ldc s3, 64(sp)
	ldc s4, 80(sp)
	cincoffsetimm sp, sp, 192
	ret
.size fpjmp_run, .-fpjmp_run
.option pop
