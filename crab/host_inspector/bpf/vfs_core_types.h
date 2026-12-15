#ifndef CRAB_VFS_CORE_TYPES_H
#define CRAB_VFS_CORE_TYPES_H

#include <linux/types.h>

typedef __u32 dev_t;
typedef __u16 umode_t;
typedef unsigned int fmode_t;
typedef long long loff_t;
typedef int pid_t;

#ifndef S_IFMT
#define S_IFMT  00170000
#define S_IFLNK 0120000
#define S_IFREG 0100000
#define S_IFDIR 0040000
#endif

#define CRAB_S_ISREG(m) (((m) & S_IFMT) == S_IFREG)
#define CRAB_S_ISDIR(m) (((m) & S_IFMT) == S_IFDIR)
#define CRAB_S_ISLNK(m) (((m) & S_IFMT) == S_IFLNK)

#define CRAB_FMODE_READ    0x1U
#define CRAB_FMODE_WRITE   0x2U
#define CRAB_FMODE_CREATED 0x100000U

#ifndef O_TRUNC
#define O_TRUNC 00001000
#endif

#ifndef PROT_WRITE
#define PROT_WRITE 0x2UL
#endif

#ifndef MAP_SHARED
#define MAP_SHARED 0x01UL
#endif

#ifndef CRAB_RENAME_EXCHANGE
#define CRAB_RENAME_EXCHANGE (1U << 1)
#endif

struct qstr {
  union {
    struct {
      __u32 hash;
      __u32 len;
    };
    __u64 hash_len;
  };
  const unsigned char *name;
} __attribute__((preserve_access_index));

struct super_block {
  dev_t s_dev;
} __attribute__((preserve_access_index));

struct inode {
  umode_t i_mode;
  struct super_block *i_sb;
  unsigned long i_ino;
} __attribute__((preserve_access_index));

struct dentry {
  struct dentry *d_parent;
  struct qstr d_name;
  struct inode *d_inode;
  struct super_block *d_sb;
} __attribute__((preserve_access_index));

struct vfsmount;

struct path {
  struct vfsmount *mnt;
  struct dentry *dentry;
} __attribute__((preserve_access_index));

struct file {
  fmode_t f_mode;
  unsigned int f_flags;
  struct path f_path;
  struct inode *f_inode;
} __attribute__((preserve_access_index));

struct fs_struct {
  struct path root;
  struct path pwd;
} __attribute__((preserve_access_index));

struct task_struct {
  pid_t pid;
  pid_t tgid;
  struct fs_struct *fs;
} __attribute__((preserve_access_index));

struct mnt_idmap;

struct renamedata {
  struct mnt_idmap *old_mnt_idmap;
  struct inode *old_dir;
  struct dentry *old_dentry;
  struct mnt_idmap *new_mnt_idmap;
  struct inode *new_dir;
  struct dentry *new_dentry;
  struct inode **delegated_inode;
  unsigned int flags;
} __attribute__((preserve_access_index));

struct dir_context;

#endif /* CRAB_VFS_CORE_TYPES_H */
