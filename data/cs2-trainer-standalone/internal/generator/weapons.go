package generator

// WeaponNamesCN maps CS2 weapon names to Chinese names
// Matches the original CSDM project's WEAPON_CN mapping exactly
var WeaponNamesCN = map[string]string{
	// Pistols
	"glock":          "格洛克",
	"hkp2000":        "P2000",
	"p2000":          "P2000",
	"usp_silencer":   "USP消音",
	"p250":           "P250",
	"elite":          "双枪",
	"fiveseven":      "57",
	"tec9":           "TEC-9",
	"cz75a":          "CZ75",
	"deagle":         "沙漠之鹰",
	"revolver":       "R8左轮",
	// SMGs
	"mac10":          "MAC-10",
	"mp9":            "MP9",
	"mp7":            "MP7",
	"mp5sd":          "MP5",
	"ump45":          "UMP-45",
	"p90":            "P90",
	"bizon":          "PP野牛",
	// Rifles
	"galilar":        "加利尔",
	"famas":          "FAMAS",
	"ak47":           "AK-47",
	"m4a1":           "M4A1",
	"m4a1_silencer":  "M4A1消音",
	"sg556":          "SG553",
	"aug":            "AUG",
	"ssg08":          "连狙",
	"awp":            "AWP",
	"g3sg1":          "G3SG1",
	"scar20":         "SCAR-20",
	// Heavy
	"nova":           "NOVA",
	"xm1014":         "XM1014",
	"sawedoff":       "短管",
	"mag7":           "MAG-7",
	"m249":           "M249",
	"negev":          "NEGEV",
	// Equipment
	"knife":          "刀",
	"knife_t":        "刀",
	"bayonet":        "刀",
	"hegrenade":      "高爆手雷",
	"flashbang":      "闪光弹",
	"smokegrenade":   "烟雾弹",
	"molotov":        "燃烧瓶",
	"incgrenade":     "燃烧弹",
	"decoy":          "诱饵弹",
	"c4":             "C4",
}

// WeaponToCN converts a CS2 weapon name to Chinese
func WeaponToCN(weapon string) string {
	if weapon == "" {
		return ""
	}
	// Strip "weapon_" prefix if present
	w := weapon
	if len(w) > 7 && w[:7] == "weapon_" {
		w = w[7:]
	}
	if name, ok := WeaponNamesCN[w]; ok {
		return name
	}
	return w
}
