#include <stddef.h>
#include <stdint.h>

/* Each write is one aligned 32-bit device transaction. Never use memcpy
 * on the MMIO destination. The input is ordinary little-endian RAM. */
void t510_write_words(volatile uint32_t *destination,
                      const unsigned char *source, size_t count)
{
    while (count--) {
        const uint32_t word = ((uint32_t)source[0]) |
                              ((uint32_t)source[1] << 8) |
                              ((uint32_t)source[2] << 16) |
                              ((uint32_t)source[3] << 24);
        *destination++ = word;
        source += 4;
    }
#if defined(__aarch64__)
    __asm__ volatile("dmb osh" ::: "memory");
#endif
}

/* DMA descriptors have completed before this call. Read each device word
 * exactly once, using its native width. Only the destination is ordinary RAM
 * and may have arbitrary alignment. count is the number of 64-bit words. */
void t510_read_words(const volatile uint64_t *source,
                     unsigned char *destination, size_t count)
{
#if defined(__aarch64__)
    __asm__ volatile("dmb osh" ::: "memory");
#endif
    while (count--) {
        uint64_t value = *source++;
#if defined(__GNUC__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
        /* The temporary contains the full word already. This RAM-to-RAM copy
         * permits unaligned output without widening device transactions. */
        __builtin_memcpy(destination, &value, sizeof value);
        destination += sizeof value;
#else
        for (unsigned int byte = 0; byte < 8; ++byte) {
            *destination++ = (unsigned char)value;
            value >>= 8;
        }
#endif
    }
#if defined(__aarch64__)
    __asm__ volatile("dmb osh" ::: "memory");
#endif
}
