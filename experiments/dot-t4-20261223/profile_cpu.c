#define _GNU_SOURCE
#include <dlfcn.h>
#include <link.h>
#include <stdint.h>
#include <signal.h>
#include <stdlib.h>
#include <sys/time.h>
#include <ucontext.h>
#include <unistd.h>
#include <fcntl.h>
static int fd=-1;
static uintptr_t base;
static int phdr(struct dl_phdr_info *p,size_t n,void *arg) { if(!p->dlpi_name || !*p->dlpi_name) {base=p->dlpi_addr;return 1;} return 0; }
static void sample(int s,siginfo_t *info,void *v) {
#if defined(__x86_64__)
    ucontext_t *u=v; uintptr_t pc=(uintptr_t)u->uc_mcontext.gregs[REG_RIP]-base;
    if(fd>=0) (void)write(fd,&pc,sizeof(pc));
#endif
}
__attribute__((constructor)) static void begin(void) {
    const char *path=getenv("GOLX_SAMPLE_PATH"); if(!path)return;
    fd=open(path,O_WRONLY|O_TRUNC|O_CREAT,0600); if(fd<0)return;
    dl_iterate_phdr(phdr,0);
    struct sigaction act={0};act.sa_flags=SA_SIGINFO|SA_RESTART;act.sa_sigaction=sample;sigemptyset(&act.sa_mask);sigaction(SIGPROF,&act,0);
    struct itimerval it={{0,1500},{0,1500}};setitimer(ITIMER_PROF,&it,0);
}
