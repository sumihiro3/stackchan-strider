// 電池(リチウムイオン 1 セル)の電圧から、残りの量 [%] を出す。機器には依存しない(native の単体テストで使う)。
#pragma once

namespace battery {

/**
 * 電圧 [V] を残りの量 [%](0〜100)に直す。放電の曲線を折れ線で近似する。
 * @return 電圧が読めない(1 V 未満)ときは -1
 */
int percentFromVolts(float volts);

}  // namespace battery
