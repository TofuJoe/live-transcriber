/*
 * LD_PRELOAD shim for the GPU worker: make Intel's OpenCL driver able to free
 * GPU memory on pre-Xe2 iGPUs running the xe kernel driver.
 *
 * To unmap a buffer, intel-compute-runtime asks gmmlib for a PAT index. On
 * Gen12 (Iris Xe) gmmlib has none and returns GMM_PAT_ERROR, which is passed on
 * unchecked as pat_index 0xffff. The kernel rejects that with EINVAL, the driver
 * closes the buffer anyway, and the surviving mapping pins its memory until the
 * process dies: ~97 MB per Whisper phrase, invisible in per-process accounting.
 *
 * The index has no meaning for an unmap; it only has to be valid. Fixed upstream
 * by compute-runtime 262951d28c (2026-11-10), not in release 26.44. Delete this
 * once the installed driver has it; until then it is inert on a fixed driver.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdarg.h>
#include <drm/xe_drm.h>

int ioctl(int fd, unsigned long request, ...)
{
	static int (*real)(int, unsigned long, void *);
	va_list ap;
	void *arg;

	va_start(ap, request);
	arg = va_arg(ap, void *);
	va_end(ap);

	if (!real)
		real = (int (*)(int, unsigned long, void *))dlsym(RTLD_NEXT, "ioctl");

	if (request == DRM_IOCTL_XE_VM_BIND) {
		struct drm_xe_vm_bind *b = arg;

		if (b->num_binds == 1 && b->bind.op == DRM_XE_VM_BIND_OP_UNMAP &&
		    b->bind.pat_index == 0xffff)
			b->bind.pat_index = 0;
	}
	return real(fd, request, arg);
}
