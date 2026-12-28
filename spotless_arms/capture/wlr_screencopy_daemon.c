/* Persistent wlr-screencopy helper daemon for Spotless-Arms.
 * Uses zwlr_screencopy_manager_v1 + copy_with_damage into linear wl_shm,
 * publishing raw XRGB8888 pixels + damage rects + monotonic timestamps into a
 * POSIX shared-memory mapping read zero-copy by Python (StreamingEyes).
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include <wayland-client.h>

#include "wlr-screencopy-client-protocol.h"

#define SHM_MAGIC 0x53504F54u /* "SPOT" */
#define MAX_DAMAGE_RECTS 16

typedef struct __attribute__((packed)) {
    int32_t x, y, w, h;
} dmg_rect_t;

typedef struct __attribute__((packed)) {
    uint32_t magic;
    uint32_t version;
    uint32_t width;
    uint32_t height;
    uint32_t stride;
    uint64_t seq;
    uint64_t timestamp_ns;
    uint32_t n_damage;
    dmg_rect_t damage[MAX_DAMAGE_RECTS];
} shm_header_t;

static volatile sig_atomic_t g_running = 1;
static struct wl_display *g_display = NULL;
static struct wl_registry *g_registry = NULL;
static struct wl_shm *g_shm = NULL;
static struct wl_output *g_output = NULL;
static struct zwlr_screencopy_manager_v1 *g_screencopy_mgr = NULL;

static int g_out_fd = -1;
static uint8_t *g_out_map = NULL;
static size_t g_out_size = 0;

static int g_wl_fd = -1;
static uint8_t *g_wl_map = NULL;
static size_t g_wl_size = 0;
static struct wl_shm_pool *g_pool = NULL;
static struct wl_buffer *g_buffer = NULL;

static uint32_t g_buf_w = 0, g_buf_h = 0, g_buf_stride = 0, g_buf_fmt = 0;
static uint32_t g_n_dmg = 0;
static dmg_rect_t g_dmg[MAX_DAMAGE_RECTS];
static int g_frame_done = 0;
static int g_frame_failed = 0;
static uint64_t g_seq = 0;
static const char *g_shm_path = "/dev/shm/spotless_eyes_ring";

static void on_sig(int sig) {
    (void)sig;
    g_running = 0;
}

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static int ensure_buffers(uint32_t w, uint32_t h, uint32_t stride, uint32_t fmt) {
    size_t px_size = (size_t)stride * (size_t)h;
    if (g_buffer && g_buf_w == w && g_buf_h == h && g_buf_stride == stride && g_buf_fmt == fmt) {
        return 0;
    }
    if (g_buffer) { wl_buffer_destroy(g_buffer); g_buffer = NULL; }
    if (g_pool) { wl_shm_pool_destroy(g_pool); g_pool = NULL; }
    if (g_wl_map) { munmap(g_wl_map, g_wl_size); g_wl_map = NULL; }
    if (g_wl_fd >= 0) { close(g_wl_fd); g_wl_fd = -1; }

    g_wl_fd = memfd_create("spotless_wl_shm", MFD_CLOEXEC);
    if (g_wl_fd < 0) return -1;
    if (ftruncate(g_wl_fd, (off_t)px_size) < 0) return -1;
    g_wl_size = px_size;
    g_wl_map = mmap(NULL, g_wl_size, PROT_READ | PROT_WRITE, MAP_SHARED, g_wl_fd, 0);
    if (g_wl_map == MAP_FAILED) { g_wl_map = NULL; return -1; }

    g_pool = wl_shm_create_pool(g_shm, g_wl_fd, (int32_t)g_wl_size);
    g_buffer = wl_shm_pool_create_buffer(g_pool, 0, (int32_t)w, (int32_t)h, (int32_t)stride, fmt);

    if (g_out_map) { munmap(g_out_map, g_out_size); g_out_map = NULL; }
    if (g_out_fd >= 0) { close(g_out_fd); g_out_fd = -1; }

    g_out_size = sizeof(shm_header_t) + px_size;
    g_out_fd = open(g_shm_path, O_RDWR | O_CREAT, 0600);
    if (g_out_fd < 0) return -1;
    if (ftruncate(g_out_fd, (off_t)g_out_size) < 0) return -1;
    g_out_map = mmap(NULL, g_out_size, PROT_READ | PROT_WRITE, MAP_SHARED, g_out_fd, 0);
    if (g_out_map == MAP_FAILED) { g_out_map = NULL; return -1; }

    shm_header_t *hdr = (shm_header_t *)g_out_map;
    memset(hdr, 0, sizeof(*hdr));
    hdr->magic = SHM_MAGIC;
    hdr->version = 1;
    hdr->width = w;
    hdr->height = h;
    hdr->stride = stride;

    g_buf_w = w; g_buf_h = h; g_buf_stride = stride; g_buf_fmt = fmt;
    return 0;
}

static void frame_buffer(void *data, struct zwlr_screencopy_frame_v1 *frame,
                         uint32_t format, uint32_t width, uint32_t height, uint32_t stride) {
    (void)data;
    if (ensure_buffers(width, height, stride, format) != 0) {
        g_frame_failed = 1;
        return;
    }
    g_n_dmg = 0;
    if (g_seq == 0) {
        zwlr_screencopy_frame_v1_copy(frame, g_buffer);
    } else {
        zwlr_screencopy_frame_v1_copy_with_damage(frame, g_buffer);
    }
}

static void frame_flags(void *data, struct zwlr_screencopy_frame_v1 *frame, uint32_t flags) {
    (void)data; (void)frame; (void)flags;
}

static void frame_ready(void *data, struct zwlr_screencopy_frame_v1 *frame,
                        uint32_t tv_sec_hi, uint32_t tv_sec_lo, uint32_t tv_nsec) {
    (void)data; (void)frame; (void)tv_sec_hi; (void)tv_sec_lo; (void)tv_nsec;
    if (g_out_map && g_wl_map) {
        shm_header_t *hdr = (shm_header_t *)g_out_map;
        uint8_t *dst = g_out_map + sizeof(shm_header_t);
        memcpy(dst, g_wl_map, (size_t)g_buf_stride * (size_t)g_buf_h);
        hdr->n_damage = g_n_dmg > MAX_DAMAGE_RECTS ? MAX_DAMAGE_RECTS : g_n_dmg;
        if (hdr->n_damage > 0) {
            memcpy(hdr->damage, g_dmg, hdr->n_damage * sizeof(dmg_rect_t));
        }
        hdr->timestamp_ns = now_ns();
        __atomic_store_n(&hdr->seq, ++g_seq, __ATOMIC_RELEASE);
    }
    g_frame_done = 1;
}

static void frame_failed(void *data, struct zwlr_screencopy_frame_v1 *frame) {
    (void)data; (void)frame;
    g_frame_failed = 1;
}

static void frame_damage(void *data, struct zwlr_screencopy_frame_v1 *frame,
                         uint32_t x, uint32_t y, uint32_t w, uint32_t h) {
    (void)data; (void)frame;
    if (g_n_dmg < MAX_DAMAGE_RECTS) {
        g_dmg[g_n_dmg].x = (int32_t)x;
        g_dmg[g_n_dmg].y = (int32_t)y;
        g_dmg[g_n_dmg].w = (int32_t)w;
        g_dmg[g_n_dmg].h = (int32_t)h;
        g_n_dmg++;
    }
}

static void frame_linux_dmabuf(void *data, struct zwlr_screencopy_frame_v1 *frame,
                               uint32_t format, uint32_t width, uint32_t height) {
    (void)data; (void)frame; (void)format; (void)width; (void)height;
}

static void frame_buffer_done(void *data, struct zwlr_screencopy_frame_v1 *frame) {
    (void)data; (void)frame;
}

static const struct zwlr_screencopy_frame_v1_listener g_frame_listener = {
    .buffer = frame_buffer,
    .flags = frame_flags,
    .ready = frame_ready,
    .failed = frame_failed,
    .damage = frame_damage,
    .linux_dmabuf = frame_linux_dmabuf,
    .buffer_done = frame_buffer_done,
};

static uint32_t g_output_target_idx = 0;
static uint32_t g_output_seen_idx = 0;

static void reg_global(void *data, struct wl_registry *reg, uint32_t name,
                       const char *iface, uint32_t version) {
    (void)data;
    if (strcmp(iface, wl_shm_interface.name) == 0 && !g_shm) {
        g_shm = wl_registry_bind(reg, name, &wl_shm_interface, 1);
    } else if (strcmp(iface, wl_output_interface.name) == 0) {
        if (!g_output && g_output_seen_idx == g_output_target_idx) {
            g_output = wl_registry_bind(reg, name, &wl_output_interface, 1);
        }
        g_output_seen_idx++;
    } else if (strcmp(iface, zwlr_screencopy_manager_v1_interface.name) == 0 && !g_screencopy_mgr) {
        uint32_t v = version >= 3 ? 3 : version;
        g_screencopy_mgr = wl_registry_bind(reg, name, &zwlr_screencopy_manager_v1_interface, v);
    }
}

static void reg_remove(void *data, struct wl_registry *reg, uint32_t name) {
    (void)data; (void)reg; (void)name;
}

static const struct wl_registry_listener g_reg_listener = {
    .global = reg_global,
    .global_remove = reg_remove,
};

int main(int argc, char **argv) {
    if (argc > 1 && argv[1][0] != '\0') g_shm_path = argv[1];
    if (argc > 2 && argv[2][0] != '\0') {
        long idx = strtol(argv[2], NULL, 10);
        if (idx >= 0) g_output_target_idx = (uint32_t)idx;
    } else if (getenv("SPOTLESS_OUTPUT_INDEX")) {
        long idx = strtol(getenv("SPOTLESS_OUTPUT_INDEX"), NULL, 10);
        if (idx >= 0) g_output_target_idx = (uint32_t)idx;
    }
    signal(SIGTERM, on_sig);
    signal(SIGINT, on_sig);

    g_display = wl_display_connect(NULL);
    if (!g_display) {
        fprintf(stderr, "spotless wlr_screencopy_daemon: failed to connect to Wayland display\n");
        return 1;
    }
    g_registry = wl_display_get_registry(g_display);
    wl_registry_add_listener(g_registry, &g_reg_listener, NULL);
    wl_display_roundtrip(g_display);

    if (!g_shm || !g_output || !g_screencopy_mgr) {
        fprintf(stderr, "spotless wlr_screencopy_daemon: missing wl_shm/wl_output/zwlr_screencopy_manager_v1\n");
        return 2;
    }

    while (g_running) {
        g_frame_done = 0;
        g_frame_failed = 0;
        struct zwlr_screencopy_frame_v1 *frame =
            zwlr_screencopy_manager_v1_capture_output(g_screencopy_mgr, 0, g_output);
        zwlr_screencopy_frame_v1_add_listener(frame, &g_frame_listener, NULL);
        while (g_running && !g_frame_done && !g_frame_failed) {
            if (wl_display_dispatch(g_display) < 0) {
                g_running = 0;
                break;
            }
        }
        zwlr_screencopy_frame_v1_destroy(frame);
        if (g_frame_failed) usleep(10000);
    }

    if (g_buffer) wl_buffer_destroy(g_buffer);
    if (g_pool) wl_shm_pool_destroy(g_pool);
    if (g_wl_map) munmap(g_wl_map, g_wl_size);
    if (g_wl_fd >= 0) close(g_wl_fd);
    if (g_out_map) munmap(g_out_map, g_out_size);
    if (g_out_fd >= 0) close(g_out_fd);
    if (g_screencopy_mgr) zwlr_screencopy_manager_v1_destroy(g_screencopy_mgr);
    if (g_output) wl_output_destroy(g_output);
    if (g_shm) wl_shm_destroy(g_shm);
    if (g_registry) wl_registry_destroy(g_registry);
    if (g_display) wl_display_disconnect(g_display);
    return 0;
}
