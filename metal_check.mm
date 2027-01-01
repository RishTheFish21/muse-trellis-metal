// SPDX-License-Identifier: Apache-2.0
// Compile the exact runtime pipelines without reading any model weights.
#include "decoder.mm"

extern "C" int muse_check(const char* src, int kind) {
    @autoreleasepool {
        Decoder d{};
        d.dev = MTLCreateSystemDefaultDevice();
        if (!d.dev || !src) return 1;
        d.compiled = [NSMutableDictionary dictionary];
        d.width = 16;
        d.split = 4;
        d.groups = 4;
        NSArray* names = nil;
        switch (kind) {
            case 0:
                names = @[@"enter", @"append_kv", @"attend_cached", @"residual",
                          @"midway", @"readout", @"classify"];
                break;
            case 1:
                names = @[@"core"];
                break;
            case 2:
                names = @[@"mat_gate", @"mat_up", @"gate_lift", @"mat_down"];
                break;
            case 3:
                names = @[@"mat_gate", @"mat_up", @"restore", @"gate_lift", @"mat_down"];
                break;
            default: return 2;
        }
        if (!programs(&d, src, names)) return 3;
        if (kind && !programs(&d, src, names, true)) return 4;
        return 0;
    }
}
