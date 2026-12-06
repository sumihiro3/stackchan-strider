// ボタンで回る動き(くるっと 1 回転、展示の繰り返し)の順番を決める。機器には依存しない(native の単体テストで使う)。
//
//   1 回転: Idle → Ready(頭を上げて「いくよ」、READY_MS)→ Turning(目ぐるぐる、1 回転)→ Idle
//   展示:   Idle → Ready → Turning(EXHIBIT_TURNS 回転)→ Dizzy(目が回った、DIZZY_MS)→ Rest(REST_MS)→ Ready → …
//           EXHIBIT_MS たったら、その回の休みのあとで止まる
#pragma once

#include <cstdint>

namespace spin {

constexpr uint32_t READY_MS = 800;          // 回る前にためる時間
constexpr uint32_t DIZZY_MS = 4000;         // 回ったあと、目を回している時間(「めがまわる〜」の吹き出しもこの間出す)
constexpr uint32_t REST_MS = 3000;          // 展示で、目を回したあと次に回るまで休む時間
constexpr uint32_t EXHIBIT_MS = 10 * 60 * 1000;  // 展示の繰り返しを続ける時間
constexpr int EXHIBIT_TURNS = 3;             // 展示の 1 回りで回る回数
constexpr uint32_t ONCE_TIMEOUT_MS = 15000;  // 1 回転がこの時間で終わらなければ止める
constexpr uint32_t CYCLE_TIMEOUT_MS = 30000;  // 展示の 3 回転がこの時間で終わらなければ、繰り返しをやめる(床にひっかかったとき)
constexpr float TURN_DEG = 360.0f;
// 止める命令のあとに惰性で回る分。この分だけ手前で止める。2026-12-06 フローリングで、ジャイロでは惰性 約 4.5° で
// 359° まで数えたが、目で見ると 5° ほど足りなかった(ジャイロが 1% ほど多めに数える)。両方を差し引いて 1°
constexpr float COAST_DEG = 1.0f;

enum class Phase : uint8_t { Idle, Ready, Turning, Dizzy, Rest };
enum class Kind : uint8_t { Once, Loop };
enum class Face : uint8_t { Normal, Ready, Spiral, Dizzy };

/** 回るときの設定。 */
struct Settings {
    int drive = 60;       // 首の回転の速さ [%]。符号で回る向きが決まる(呼ぶ側で決める)
    float pitch = 30.0f;  // 頭を上げる角度 [°]
    float coastDeg = COAST_DEG;
};

/** いまの命令。 */
struct Output {
    bool controls = false;  // true の間はスティックより優先して、drive と pitch を使う
    int drive = 0;          // 首の回転の速さ [%]
    float pitch = 0.0f;     // うなずきの角度 [°]
    Face face = Face::Normal;
};

/** 回る動きの順番。loop() から update() を毎回呼ぶ。 */
class Mover {
public:
    /** くるっと 1 回転を始める。動いている間は何もしない(展示の繰り返しの間は止める)。 */
    void startOnce(uint32_t now, const Settings& settings);

    /** 展示の繰り返しを始める。繰り返している間なら止める。 */
    void toggleLoop(uint32_t now, const Settings& settings);

    /** 止める(止めるボタン、頭をさわった)。展示で回っている途中なら目を回してから止まる。 */
    void stop(uint32_t now);

    /** スティックが動かされた。すぐにやめて、スティックの操作に渡す(目は回さない)。 */
    void cancel();

    /**
     * 命令を更新する。
     * @param yawDeg 車体の向き [°](つないだ合計の角度。向きの符号は問わない)
     */
    Output update(uint32_t now, float yawDeg);

    Phase phase() const { return phase_; }
    Kind kind() const { return kind_; }

    /** 最後の 1 回転・展示の回転が、時間切れで止まったか。 */
    bool timedOut() const { return timedOut_; }

    /** 展示の繰り返しを続けているか(止める操作や時間切れで false になる)。 */
    bool looping() const { return looping_; }

    /** 展示の繰り返しが EXHIBIT_MS たって止まったか。 */
    bool expired() const { return expired_; }

    /** 展示を始めてから回り終えた回数(1 回りで 1)。 */
    uint32_t cycles() const { return cycles_; }

    /** Turning のときの、回り始めてから回った角度 [°]。 */
    float turned() const { return turned_; }

private:
    void begin(uint32_t now, Kind kind, const Settings& settings);
    void enter(Phase phase, uint32_t now);
    void startTurn(uint32_t now);

    Phase phase_ = Phase::Idle;
    Kind kind_ = Kind::Once;
    Settings settings_;
    uint32_t phaseMs_ = 0;
    bool haveStartYaw_ = false;
    float startYaw_ = 0;
    float turned_ = 0;
    bool timedOut_ = false;
    bool looping_ = false;
    bool expired_ = false;
    uint32_t loopStartMs_ = 0;
    uint32_t cycles_ = 0;
};

}  // namespace spin
