#include "battery_level.h"

#include <cmath>

namespace battery {

namespace {
struct Point {
    float volts;
    int percent;
};
// 休ませたときのリチウムイオン 1 セルのおおよその曲線。回っている間は電圧が下がるので、呼ぶ側でならす
constexpr Point CURVE[] = {{3.30f, 0}, {3.50f, 5}, {3.60f, 10}, {3.65f, 20}, {3.70f, 30}, {3.75f, 40},
                           {3.80f, 50}, {3.90f, 65}, {4.00f, 80}, {4.10f, 90}, {4.20f, 100}};
constexpr int N = sizeof(CURVE) / sizeof(CURVE[0]);
}  // namespace

int percentFromVolts(float volts) {
    if (volts < 1.0f) {
        return -1;
    }
    if (volts <= CURVE[0].volts) {
        return 0;
    }
    for (int i = 1; i < N; i++) {
        if (volts <= CURVE[i].volts) {
            const Point& a = CURVE[i - 1];
            const Point& b = CURVE[i];
            const float f = (volts - a.volts) / (b.volts - a.volts);
            return static_cast<int>(std::lround(a.percent + f * (b.percent - a.percent)));
        }
    }
    return 100;
}

}  // namespace battery
