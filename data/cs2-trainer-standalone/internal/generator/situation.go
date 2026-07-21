package generator

import (
	"fmt"
	"strings"
)

// BuildSituationText creates the situation description string
// New format with sequences: "HP:100 | 护甲:50 | 购买:AK-47，高爆手雷 | 武器:AK-47,刀 | 动作:蹲-静止,前进"
func BuildSituationText(health, armor int, weaponSeq, actionSeq string, purchases []string) string {
	parts := make([]string, 0, 6)

	parts = append(parts, fmt.Sprintf("HP:%d", health))

	if armor > 0 {
		parts = append(parts, fmt.Sprintf("护甲:%d", armor))
	}

	if len(purchases) > 0 {
		parts = append(parts, fmt.Sprintf("购买:%s", strings.Join(purchases, "，")))
	}

	if weaponSeq != "" {
		parts = append(parts, fmt.Sprintf("武器:%s", weaponSeq))
	}

	if actionSeq != "" {
		parts = append(parts, fmt.Sprintf("动作:%s", actionSeq))
	}

	return strings.Join(parts, " | ")
}

// BuildSituationTextSimple creates a simple situation description (snapshot at one tick)
// Format: "HP:100 | 护甲:50 | 武器:AK-47 | 开镜中 | 蹲下 | 前进(W) | 速度:250"
func BuildSituationTextSimple(health, armor int, weapon string, isScoped, isCrouching, isDefusing, isPlanting bool, flashDuration float64, movement MovementInfo) string {
	parts := make([]string, 0, 8)

	parts = append(parts, fmt.Sprintf("HP:%d", health))

	if armor > 0 {
		parts = append(parts, fmt.Sprintf("护甲:%d", armor))
	}

	if weapon != "" {
		parts = append(parts, fmt.Sprintf("武器:%s", weapon))
	}

	if isScoped {
		parts = append(parts, "开镜中")
	}
	if isCrouching {
		parts = append(parts, "蹲下")
	}
	if isDefusing {
		parts = append(parts, "拆弹中")
	}
	if isPlanting {
		parts = append(parts, "装弹中")
	}
	if flashDuration > 0 {
		parts = append(parts, fmt.Sprintf("闪盲中(%.1fs)", flashDuration))
	}

	parts = append(parts, movement.Direction)

	if movement.Moving {
		parts = append(parts, fmt.Sprintf("速度:%.1f", movement.Speed))
	}

	return strings.Join(parts, " | ")
}
