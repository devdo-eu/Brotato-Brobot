/* Game state text from the bridge (JSON) straight to the movement net input, without Python objects.
 *
 * The same result as json.loads + kinematics.honest_view + kinematics.threat_view + encode.encode(far_from_view=True,
 * far_max=48) in harness/, for the input layouts of encode.py: 32 columns, 48 (ext, the Abyss net), 51 (hole) and 69 (full,
 * the jungle net since v1.3.1). native/nn/test_nn_state.py compares both byte for byte. Training uses the Python encoder, the
 * game this one, so a change in encode.py or kinematics.py must be repeated here.
 *
 * A state this file cannot take (malformed text, a string with a backslash, a missing position, more objects than the
 * tables hold) returns a negative code and the caller goes through Python, as before this file existed. */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API __attribute__((visibility("default")))
#endif

API int mlk_forward_v(const float *feat, const int32_t *cat, const int32_t *typ, int n, float *logits, float *value);

/* ---- JSON: a flat list of nodes in text order; .next is the node after the whole subtree ---- */

enum { J_NULL, J_FALSE, J_TRUE, J_NUM, J_STR, J_ARR, J_OBJ };
enum { E_JSON = 1, E_ESCAPE, E_SIZE, E_FIELD, E_TYPE, E_FRUIT, E_NET };

typedef struct {
    const char *key, *str;
    double v; /* number; 1 for true, 0 for the rest */
    int key_len, str_len, next, count;
    uint8_t type;
} Node;

static Node *N;
static int n_node, cap_node, err;
static const char *P, *End;

static int fail(int code) {
    if (!err) err = code;
    return -1;
}

static int node_new(void) {
    if (n_node == cap_node) {
        int c = cap_node ? 2 * cap_node : 8192;
        Node *q = realloc(N, sizeof(Node) * (size_t)c);
        if (!q) return fail(E_SIZE);
        N = q;
        cap_node = c;
    }
    memset(&N[n_node], 0, sizeof(Node));
    return n_node++;
}

static inline void skip_ws(void) {
    while (P < End && (*P == ' ' || *P == '\n' || *P == '\t' || *P == '\r')) P++;
}

static inline int digit(void) { return P < End && (unsigned)(*P - '0') < 10; }

/* At most 15 digits without an exponent: digits and the power of ten are exact, so one division rounds correctly.
 * The rest goes through strtod (the text ends with a zero byte, which the caller guarantees). */
static double parse_num(void) {
    static const double p10[16] = {1, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15};
    const char *b = P;
    int neg = 0, digits = 0, frac = 0;
    uint64_t m = 0;
    if (P < End && *P == '-') { neg = 1; P++; }
    if (!digit()) { fail(E_JSON); return 0; } /* also nan, inf */
    while (digit()) { m = m * 10 + (uint64_t)(*P++ - '0'); digits++; }
    if (P < End && *P == '.') {
        P++;
        while (digit()) { m = m * 10 + (uint64_t)(*P++ - '0'); digits++; frac++; }
    }
    if (digits > 15 || (P < End && (*P == 'e' || *P == 'E'))) {
        char *q;
        double v = strtod(b, &q);
        if (q == b || q > End) { fail(E_JSON); return 0; }
        P = q;
        return v;
    }
    double v = (double)m / p10[frac];
    return neg ? -v : v;
}

static void parse_str(const char **s, int *len) {
    const char *b = ++P;
    while (P < End && *P != '"') {
        if (*P == '\\') { fail(E_ESCAPE); return; }
        P++;
    }
    if (P >= End) { fail(E_JSON); return; }
    *s = b;
    *len = (int)(P++ - b);
}

static int literal(const char *s, int len) {
    if (End - P < len || memcmp(P, s, (size_t)len)) { fail(E_JSON); return 0; }
    P += len;
    return 1;
}

static void parse_val(const char *key, int key_len, int depth) {
    skip_ws();
    if (P >= End || depth > 16) { fail(E_JSON); return; }
    int i = node_new();
    if (i < 0) return;
    N[i].key = key;
    N[i].key_len = key_len;
    char c = *P;
    if (c == '{' || c == '[') {
        char close = c == '{' ? '}' : ']';
        int cnt = 0;
        P++;
        skip_ws();
        if (P < End && *P == close) P++;
        else for (;;) {
            const char *k = NULL;
            int kl = 0;
            if (c == '{') {
                skip_ws();
                if (P >= End || *P != '"') { fail(E_JSON); return; }
                parse_str(&k, &kl);
                skip_ws();
                if (err || P >= End || *P++ != ':') { fail(E_JSON); return; }
            }
            parse_val(k, kl, depth + 1);
            if (err) return;
            cnt++;
            skip_ws();
            if (P >= End) { fail(E_JSON); return; }
            if (*P == ',') { P++; continue; }
            if (*P++ == close) break;
            fail(E_JSON);
            return;
        }
        N[i].type = c == '{' ? J_OBJ : J_ARR;
        N[i].count = cnt;
    } else if (c == '"') {
        const char *s = NULL;
        int l = 0;
        parse_str(&s, &l);
        N[i].type = J_STR;
        N[i].str = s;
        N[i].str_len = l;
    } else if (c == 't') {
        if (literal("true", 4)) { N[i].type = J_TRUE; N[i].v = 1; }
    } else if (c == 'f') {
        if (literal("false", 5)) N[i].type = J_FALSE;
    } else if (c == 'n') {
        literal("null", 4);
    } else {
        double v = parse_num();
        N[i].type = J_NUM;
        N[i].v = v;
    }
    N[i].next = n_node;
}

/* ---- access, with the defaults of dict.get(...) or 0 ---- */

#define KEY(s) s, (int)sizeof(s) - 1
#define EACH(e, list) for (int e##_n = arr_len(list), e = (list) + 1; e##_n > 0; e##_n--, e = N[e].next)

static int get(int o, const char *k, int len) {
    if (o < 0 || N[o].type != J_OBJ) return -1;
    int i = o + 1;
    for (int c = N[o].count; c--; i = N[i].next)
        if (N[i].key_len == len && !memcmp(N[i].key, k, (size_t)len)) return i;
    return -1;
}

static double num(int i) { return i < 0 ? 0 : N[i].v; }

static int truth(int i) {
    if (i < 0) return 0;
    const Node *n = &N[i];
    return n->type == J_STR ? n->str_len > 0 : n->type >= J_ARR ? n->count > 0 : n->v != 0;
}

static int is_str(int i, const char *s, int len) {
    return i >= 0 && N[i].type == J_STR && N[i].str_len == len && !memcmp(N[i].str, s, (size_t)len);
}

static int arr_len(int i) { return i < 0 || N[i].type != J_ARR ? 0 : N[i].count; }

static int item(int i, int k) {
    if (k >= arr_len(i)) return fail(E_FIELD);
    int j = i + 1;
    while (k--) j = N[j].next;
    return j;
}

/* element k of a list, 0 when there is none */
static double el(int i, int k) { return k < arr_len(i) ? N[item(i, k)].v : 0; }

/* a required point [x, y]; a position far outside any map (1e999 reads as inf) is refused: it would not fit the int of a
 * material cell or of the steps along a laser */
static void point(int i, double *x, double *y) {
    if (arr_len(i) < 2) { fail(E_FIELD); *x = *y = 0; return; }
    *x = N[i + 1].v;
    *y = N[N[i + 1].next].v;
    if (!(fabs(*x) < 1e7 && fabs(*y) < 1e7)) { fail(E_FIELD); *x = *y = 0; }
}

static double or_def(double v, double def) { return v != 0 ? v : def; }
static double clamp(double v, double lo, double hi) { return v < lo ? lo : v > hi ? hi : v; }
static double hyp(double a, double b) { return (double)sqrtl((long double)a * a + (long double)b * b); }

static int width, ext, hole, full; /* columns of a token and what they hold */

static uint32_t crc(const char *s, int n) {
    static uint32_t tab[256];
    if (!tab[1])
        for (uint32_t x = 0; x < 256; x++) {
            uint32_t c = x;
            for (int k = 0; k < 8; k++) c = c & 1 ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            tab[x] = c;
        }
    uint32_t c = ~0u;
    for (int k = 0; k < n; k++) c = tab[(c ^ (uint8_t)s[k]) & 255] ^ (c >> 8);
    return ~c;
}

/* rows of the type table of the full layout (type_rows.py), found through the hash of the name; row 0 = free slot */
#define MAX_NAME 1024
static struct { char s[60]; int len, row; } name_tab[2 * MAX_NAME];
static int n_names;

/* names: the names of type_rows.NAMES in order, a line each; they get rows 2, 3, ... Returns their number or a negative code. */
API int mlk_state_types(const char *names) {
    memset(name_tab, 0, sizeof name_tab);
    n_names = 0;
    for (int row = 2; *names; row++) {
        int l = (int)strcspn(names, "\n");
        if (l < 1 || l > (int)sizeof name_tab[0].s || row >= MAX_NAME) { n_names = 0; return -E_SIZE; }
        uint32_t k = crc(names, l) % (2 * MAX_NAME);
        while (name_tab[k].row) k = (k + 1) % (2 * MAX_NAME);
        memcpy(name_tab[k].s, names, (size_t)l);
        name_tab[k].len = l;
        name_tab[k].row = row;
        n_names++;
        names += l + (names[l] == '\n');
    }
    return n_names;
}

/* encode.type_id, 1 + crc32(name) % 1023, or type_rows.type_id with the full layout */
static int type_id(int i) {
    if (i < 0 || N[i].type != J_STR || !N[i].str_len) return 0;
    uint32_t c = crc(N[i].str, N[i].str_len);
    if (!full) return 1 + (int)(c % 1023);
    for (uint32_t k = c % (2 * MAX_NAME); name_tab[k].row; k = (k + 1) % (2 * MAX_NAME))
        if (name_tab[k].len == N[i].str_len && !memcmp(name_tab[k].s, N[i].str, (size_t)name_tab[k].len)) return name_tab[k].row;
    return 1; /* type_rows.UNKNOWN */
}

/* ---- objects of one category, sorted by distance like the stable sorted() ---- */

#define MAX_OBJ 4096
#define MAX_TOK 128
#define F_BASE 32
#define F_EXT 48
#define F_HOLE 51
#define F_FULL 69 /* 32 base, 16 ext, 19 hole, 2 of encode.player_full */
#define TGT_OUT 300.0
#define SCALE 500.0

typedef struct { double d; int node; double x, y; } Obj;
typedef struct { int n; Obj o[MAX_OBJ]; } List;

static List A, B;
static double px, py;

static void add(List *l, int node, double x, double y) {
    if (l->n == MAX_OBJ) { fail(E_SIZE); return; }
    double a = x - px, b = y - py;
    l->o[l->n++] = (Obj){a * a + b * b, node, x, y};
}

/* leaves the c nearest, nearest first */
static int nearest(List *l, int c) {
    Obj best[64];
    int m = 0;
    for (int k = 0; k < l->n; k++) {
        double d = l->o[k].d;
        if (m == c && !(d < best[m - 1].d)) continue;
        int j = m < c ? m++ : m - 1;
        for (; j > 0 && d < best[j - 1].d; j--) best[j] = best[j - 1];
        best[j] = l->o[k];
    }
    memcpy(l->o, best, sizeof(Obj) * (size_t)m);
    return l->n = m;
}

static void add_all(List *l, int list) {
    l->n = 0;
    EACH(e, list) {
        double x, y;
        point(get(e, KEY("pos")), &x, &y);
        add(l, e, x, y);
    }
}

/* ---- what the player sees: camera frame and fog (honest_view), threat radius (threat_view) ---- */

static double cam[4], fog_r;
static int fog;

static int visible(double x, double y, double r) {
    if (!(cam[0] - r <= x && x <= cam[2] + r && cam[1] - r <= y && y <= cam[3] + r)) return 0;
    return !fog || hyp(x - px, y - py) <= fog_r + r;
}

/* the point of segment a-b closest to (x, y); returns the squared length of the segment */
static double seg_near(double x, double y, const double s[4], double *qx, double *qy) {
    double vx = s[2] - s[0], vy = s[3] - s[1], l2 = vx * vx + vy * vy;
    double u = l2 <= 0 ? 0 : clamp(((x - s[0]) * vx + (y - s[1]) * vy) / l2, 0, 1);
    *qx = s[0] + u * vx;
    *qy = s[1] + u * vy;
    return l2;
}

static double seg_dist(double x, double y, const double s[4]) {
    double vx = s[2] - s[0], vy = s[3] - s[1], l2 = vx * vx + vy * vy;
    double u = l2 <= 0 ? 0 : clamp(((x - s[0]) * vx + (y - s[1]) * vy) / l2, 0, 1);
    return hyp(x - s[0] - u * vx, y - s[1] - u * vy);
}

static void segment(int slash, double s[4]) {
    int g = get(slash, KEY("seg"));
    if (arr_len(g) < 2) { fail(E_FIELD); return; }
    point(item(g, 0), &s[0], &s[1]);
    point(item(g, 1), &s[2], &s[3]);
}

/* ---- rows ---- */

static float *Feat;
static int32_t *Cat, *Typ;
static int n_tok;
static double map_box[4];

/* the first six columns; returns the row (rows over the limit are written aside and dropped) */
static float *row(double x, double y, double vx, double vy, double r, int cat, int typ) {
    static float dropped[F_FULL];
    float *f = n_tok < MAX_TOK ? Feat + n_tok * width : dropped;
    if (n_tok < MAX_TOK) { Cat[n_tok] = cat; Typ[n_tok] = typ; }
    n_tok++;
    memset(f, 0, sizeof(float) * (size_t)width);
    double dx = (x - px) / SCALE, dy = (y - py) / SCALE;
    f[0] = (float)dx;
    f[1] = (float)dy;
    f[2] = (float)(vx / SCALE);
    f[3] = (float)(vy / SCALE);
    f[4] = (float)(r / 50.0);
    f[5] = (float)hyp(dx, dy);
    return f;
}

static void enemy_row(const Obj *o, int cat, int self) {
    int vel = -1, state = -1, dir = -1, attack = -1, range = -1, move_target = -1, type = -1, target = -1;
    int elite = 0, boosted = 0, harmless = 0, hit = -1, shoot_range = -1;
    double r = 0, hp = 0, dmg = 0, speed = 0, charge_v = 0, charge_left = 0, wind_left = 0, duration = 0, charge_speed = 0;
    double charge_cd = 0, recover = 0, shot_in = 0, move_speed = 0, shoot_cd = 0;
    int i = o->node + 1;
    for (int c = N[o->node].count; c--; i = N[i].next) {
        const char *k = N[i].key;
        int l = N[i].key_len;
        double v = N[i].v;
#define IS(s) (l == (int)sizeof(s) - 1 && !memcmp(k, s, (size_t)l))
        switch (l) {
        case 1: if (IS("r")) r = v; break;
        case 2: if (IS("hp")) hp = v; break;
        case 3: if (IS("vel")) vel = i; else if (IS("dmg")) dmg = v; break;
        case 4: if (IS("type")) type = i; else if (IS("boss")) elite |= truth(i); break;
        case 5: if (IS("speed")) speed = v; else if (IS("state")) state = i; else if (IS("elite")) elite |= truth(i); break;
        case 6: if (IS("attack")) attack = i; else if (IS("target")) target = i; break;
        case 7: if (IS("boosted")) boosted = truth(i); else if (IS("shot_in")) shot_in = v; else if (IS("hit_pos")) hit = i; break;
        case 8: if (IS("charge_v")) charge_v = v; else if (IS("harmless")) harmless = truth(i); else if (IS("shoot_cd")) shoot_cd = v; break;
        case 9: if (IS("wind_left")) wind_left = v; else if (IS("charge_cd")) charge_cd = v; break;
        case 10: if (IS("charge_dir")) dir = i; else if (IS("move_speed")) move_speed = v; break;
        case 11: if (IS("charge_left")) charge_left = v; else if (IS("move_target")) move_target = i; else if (IS("shoot_range")) shoot_range = i; break;
        case 12: if (IS("charge_speed")) charge_speed = v; else if (IS("charge_range")) range = i; else if (IS("recover_left")) recover = v; break;
        case 15: if (IS("charge_duration")) duration = v; break;
        }
    }
    int shoots = is_str(attack, KEY("shoot"));
    /* encode.EXT_ID: diplocaulus_stats shares its hash with another enemy of the Abyss */
    int id = ext && !full && is_str(type, KEY("diplocaulus_stats")) ? 1019 : type_id(type);
    float *f = row(o->x, o->y, el(vel, 0), el(vel, 1), r, cat, id);
    f[6] = (float)(log1p(hp > 0 ? hp : 0) / 10.0);
    f[7] = (float)(dmg / 50.0);
    f[8] = (float)(speed / SCALE);
    f[9] = (float)is_str(state, KEY("winding_up"));
    f[10] = (float)is_str(state, KEY("charging"));
    f[11] = (float)el(dir, 0);
    f[12] = (float)el(dir, 1);
    f[13] = (float)(charge_v / 1000.0);
    f[14] = (float)charge_left;
    f[15] = (float)wind_left;
    f[16] = (float)boosted;
    f[17] = (float)elite;
    f[18] = (float)is_str(attack, KEY("charge"));
    f[19] = (float)shoots;
    f[20] = (float)is_str(attack, KEY("spawn"));
    f[21] = (float)harmless;
    f[22] = (float)(self >= 0 && target >= 0 && N[self].type == J_NUM && N[target].type == J_NUM && N[target].v == N[self].v);
    f[23] = (float)duration;
    f[24] = (float)(charge_speed / 1000.0);
    f[25] = (float)((charge_cd < 10.0 ? charge_cd : 10.0) / 5.0);
    f[26] = (float)((arr_len(range) ? el(range, 1) : num(range)) / SCALE);
    f[27] = (float)recover;
    f[28] = (float)((shot_in < 10.0 ? shot_in : 10.0) / 5.0);
    f[29] = (float)(move_speed / 1000.0);
    if (full && truth(move_target)) { /* a target far outside the map is none (encode.TGT_OUT) */
        double x = el(move_target, 0), y = el(move_target, 1);
        if (!(map_box[0] - TGT_OUT <= x && x <= map_box[2] + TGT_OUT && map_box[1] - TGT_OUT <= y && y <= map_box[3] + TGT_OUT))
            move_target = -1;
    }
    if (truth(move_target)) {
        f[30] = (float)((el(move_target, 0) - px) / SCALE);
        f[31] = (float)((el(move_target, 1) - py) / SCALE);
    }
    if (ext) { /* encode.ext_enemy */
        if (truth(hit)) f[F_BASE + 13] = (float)clamp((el(hit, 1) - o->y) / 50.0, -4, 4);
        if (shoots) {
            f[F_BASE + 14] = (float)((shoot_cd < 10.0 ? shoot_cd : 10.0) / 5.0);
            f[F_BASE + 15] = (float)clamp(el(shoot_range, 1) / SCALE, -4, 4);
        }
    }
}

static int is_laser(int e) { return truth(get(e, KEY("laser"))) && truth(get(e, KEY("slash"))); }
static int has_seg(int slash) { return slash >= 0 && N[slash].type == J_OBJ && truth(get(slash, KEY("seg"))); }

static void projectile_row(const Obj *o) {
    int e = o->node, vel = get(e, KEY("vel")), slash = get(e, KEY("slash")), arming = truth(get(e, KEY("arming")));
    float *f = row(o->x, o->y, el(vel, 0), el(vel, 1), num(get(e, KEY("r"))), 2, 0);
    f[6] = (float)(num(get(e, KEY("dmg"))) / 50.0);
    f[7] = (float)truth(get(e, KEY("sinus")));
    f[8] = (float)truth(slash);
    f[9] = (float)truth(get(e, KEY("rotating")));
    f[10] = (float)arming;
    double t_on = num(get(slash, KEY("t_on"))), t_off = num(get(slash, KEY("t_off"))), half_w = num(get(slash, KEY("half_w")));
    int dir = get(slash, KEY("dir")), active = truth(get(slash, KEY("active")));
    if (is_laser(e)) {
        f[11] = 1;
        f[12] = (float)el(dir, 0);
        f[13] = (float)el(dir, 1);
        f[14] = (float)(half_w / 50.0);
        f[15] = (float)active;
        f[16] = (float)clamp(t_on, 0, 5);
        f[17] = (float)clamp(t_off, 0, 5);
    }
    if (!ext) return;
    f += F_BASE; /* encode.ext_proj */
    if (has_seg(slash)) {
        double s[4], x, y;
        segment(slash, s);
        double l2 = seg_near(px, py, s, &x, &y);
        f[0] = (float)clamp(t_on, -5, 5);
        f[1] = (float)clamp(t_off, -5, 5);
        f[2] = (float)clamp((x - px) / SCALE, -4, 4);
        f[3] = (float)clamp((y - py) / SCALE, -4, 4);
        f[4] = (float)el(dir, 0);
        f[5] = (float)el(dir, 1);
        f[6] = (float)clamp(sqrt(l2) / 2.0 / SCALE, -4, 4);
        f[7] = (float)(half_w / 50.0);
        f[8] = (float)active;
    } else if (arming) {
        f[0] = (float)clamp(num(get(e, KEY("t_active"))), -5, 5);
    }
    int c = get(e, KEY("center"));
    if (truth(c)) {
        f[9] = (float)clamp(num(get(e, KEY("omega"))) / 3.0, -5, 5);
        f[10] = (float)clamp((el(c, 0) - px) / SCALE, -4, 4);
        f[11] = (float)clamp((el(c, 1) - py) / SCALE, -4, 4);
        f[12] = (float)clamp(num(get(e, KEY("orbit_r"))) / SCALE, -4, 4);
    }
}

/* encode._ext_far: a projectile outside the threat radius that passes the player closer than 150 px within 0.6 s */
static int passes_near(int e, double x, double y) {
    int slash = get(e, KEY("slash")), c = get(e, KEY("center")), vel = get(e, KEY("vel"));
    double om = num(get(e, KEY("omega")));
    if (om != 0 && truth(c)) {
        double cx = el(c, 0), cy = el(c, 1), r = hyp(x - cx, y - cy), a = atan2(y - cy, x - cx);
        for (int k = 0; k < 7; k++) {
            double b = a + om * 0.6 * k / 6;
            if (hyp(cx + r * cos(b) - px, cy + r * sin(b) - py) <= 150.0) return 1;
        }
        return 0;
    }
    double s[4] = {x, y, x + el(vel, 0) * 0.6, y + el(vel, 1) * 0.6}, qx, qy;
    if (has_seg(slash)) segment(slash, s);
    seg_near(px, py, s, &qx, &qy);
    return hyp(qx - px, qy - py) <= 150.0;
}

/* ---- jungle holes: encode.player_hole with kinematics.holes, hole_step and push_out ---- */

typedef struct { double ax, ay, bx, by, r, gap, dx, dy, d; } Hole;
#define MAX_HOLE 64
#define HOLE_R 300.0

/* vector from the capsule axis to (x, y); returns its length */
static double off_axis(const Hole *h, double x, double y, double *cx, double *cy) {
    double vx = h->bx - h->ax, vy = h->by - h->ay, l2 = vx * vx + vy * vy;
    double u = l2 <= 0 ? 0 : clamp(((x - h->ax) * vx + (y - h->ay) * vy) / l2, 0, 1);
    *cx = h->ax + u * vx;
    *cy = h->ay + u * vy;
    return hyp(x - *cx, y - *cy);
}

static void hole_step(double *x, double *y, double dx, double dy, double s, const Hole *h, int n) {
    double cx, cy, len = hyp(dx, dy);
    for (int i = 0; i < n; i++) {
        double d = off_axis(&h[i], *x, *y, &cx, &cy);
        if (1e-6 < d && d < h[i].r + s && (dx * (*x - cx) + dy * (*y - cy)) / d < -0.9 * len) return;
    }
    *x += dx * s;
    *y += dy * s;
    for (int i = 0; i < n; i++) {
        double d = off_axis(&h[i], *x, *y, &cx, &cy), r = h[i].r;
        if (!(d < r)) continue;
        if (d < 1e-6) { *x = cx; *y = cy - r; }
        else { *x = cx + (*x - cx) / d * r; *y = cy + (*y - cy) / d * r; }
    }
}

/* distance from (x, y) in direction (ux, uy) to the capsule of radius r; HUGE_VAL when the ray misses it */
static double ray(double x, double y, double ux, double uy, const Hole *h, double r) {
    double best = HUGE_VAL, ends[2][2] = {{h->ax, h->ay}, {h->bx, h->by}};
    double vx = h->bx - h->ax, vy = h->by - h->ay, len = hyp(vx, vy);
    for (int i = 0; i < 2; i++) {
        double dx = x - ends[i][0], dy = y - ends[i][1], b = dx * ux + dy * uy;
        double q = b * b - (dx * dx + dy * dy - r * r);
        if (b < 0 && q >= 0) {
            double t = -b - sqrt(q);
            if (t < 0) t = 0;
            if (t < best) best = t;
        }
    }
    if (len > 0) {
        double wx = vx / len, wy = vy / len;
        for (int i = 0; i < 2; i++) {
            double nx = i ? wy : -wy, ny = i ? -wx : wx, un = ux * nx + uy * ny;
            double b = (x - h->ax) * nx + (y - h->ay) * ny - r;
            if (un < 0 && b >= -1e-9) {
                double t = (b > 0 ? b : 0) / -un, w = (x + t * ux - h->ax) * wx + (y + t * uy - h->ay) * wy;
                if (0 <= w && w <= len && t < best) best = t;
            }
        }
    }
    return best;
}

static void hole_cols(float *f, int holes, int player) {
    /* kinematics.DIRS[1..8] */
    static const double dirs[8][2] = {{0x0p+0, -0x1p+0}, {0x1.6a09e667f3bccp-1, -0x1.6a09e667f3bcdp-1}, {0x1p+0, -0x1.1a62633145c07p-54},
                                      {0x1.6a09e667f3bcdp-1, 0x1.6a09e667f3bccp-1}, {0x1.1a62633145c07p-53, 0x1p+0},
                                      {-0x1.6a09e667f3bccp-1, 0x1.6a09e667f3bcdp-1}, {-0x1p+0, 0x1.a79394c9e8a0ap-53},
                                      {-0x1.6a09e667f3bcep-1, -0x1.6a09e667f3bcbp-1}};
    Hole h[MAX_HOLE];
    int n = 0, body = get(player, KEY("body"));
    double ox = 0, oy = -12.0, br = or_def(el(body, 1), 24.0);
    if (arr_len(body) && truth(item(body, 0))) {
        point(item(body, 0), &ox, &oy);
        ox -= px;
        oy -= py;
    }
    EACH(e, holes) {
        Hole q;
        double cx, cy;
        point(get(e, KEY("a")), &q.ax, &q.ay);
        point(get(e, KEY("b")), &q.bx, &q.by);
        q.ax -= ox; q.ay -= oy; q.bx -= ox; q.by -= oy;
        q.r = num(get(e, KEY("r"))) + br;
        off_axis(&q, px, py, &cx, &cy);
        /* the same order of subtractions as in player_hole */
        double vx = q.bx - q.ax, vy = q.by - q.ay, l2 = vx * vx + vy * vy;
        double u = l2 <= 0 ? 0 : clamp(((px - q.ax) * vx + (py - q.ay) * vy) / l2, 0, 1);
        q.dx = px - q.ax - u * vx;
        q.dy = py - q.ay - u * vy;
        q.d = hyp(q.dx, q.dy);
        q.gap = q.d - q.r;
        if (!(q.gap < HOLE_R)) continue;
        if (n == MAX_HOLE) { fail(E_SIZE); return; }
        int j = n++;
        for (; j > 0 && q.gap < h[j - 1].gap; j--) h[j] = h[j - 1];
        h[j] = q;
    }
    if (!n) return;
    double g = h[0].gap, close = 1.0 - (g > 0 ? g : 0) / HOLE_R, step = num(get(player, KEY("speed"))) * 0.1;
    if (h[0].d > 1e-6) {
        f[16] = (float)(h[0].dx / h[0].d * close);
        f[17] = (float)(h[0].dy / h[0].d * close);
    }
    if (g < -3.0) { f[18] = 1; return; }
    for (int i = 0; i < 8; i++) {
        double len = hyp(dirs[i][0], dirs[i][1]), ux = dirs[i][0] / len, uy = dirs[i][1] / len, t = HOLE_R;
        if (g < step && step > 0) {
            double x = px, y = py;
            for (int k = 0; k < 6; k++) hole_step(&x, &y, ux, uy, step / 6, h, n);
            double v = 1.0 - hyp(x - px, y - py) / step;
            f[i] = v > 1e-6 ? (float)v : 0;
        }
        double best = HUGE_VAL;
        for (int k = 0; k < n; k++) {
            double v = ray(px, py, ux, uy, &h[k], h[k].r < h[k].d ? h[k].r : h[k].d);
            if (v < best) best = v;
        }
        if (best < HUGE_VAL) t = best;
        double v = 1.0 - t / HOLE_R;
        f[8 + i] = v > 0 ? (float)v : 0;
    }
}

/* ---- the whole state ---- */

/* near enemies to A, the other visible ones to B */
static void split_enemies(int list, const double b[4], double threat) {
    A.n = B.n = 0;
    EACH(e, list) {
        double x, y, r = or_def(num(get(e, KEY("r"))), 16.0);
        point(get(e, KEY("pos")), &x, &y);
        if (!visible(x, y, r)) continue;
        int run = get(e, KEY("border_run")), near;
        if (run >= 0 && N[run].type != J_NULL) { /* a run from edge to edge: the whole path counts */
            int t = get(run, KEY("target"));
            double s[4] = {x, y, x < (b[0] + b[2]) / 2.0 ? x + (b[2] - b[0]) : x - (b[2] - b[0]), y};
            if (truth(t)) point(t, &s[2], &s[3]);
            near = seg_dist(px, py, s) <= threat + r + 50.0;
        } else {
            near = hyp(x - px, y - py) <= threat + r;
        }
        add(near ? &A : &B, e, x, y);
    }
}

/* visible projectiles within the threat radius to A (a laser at the point of its beam closest to the player); with the
 * ext layout the ones that come close to B */
static void split_projectiles(int list, double threat) {
    A.n = B.n = 0;
    EACH(e, list) {
        double x, y, r = or_def(num(get(e, KEY("r"))), 8.0);
        point(get(e, KEY("pos")), &x, &y);
        int near;
        double tx = x, ty = y;
        if (is_laser(e)) {
            double s[4] = {0};
            segment(get(e, KEY("slash")), s);
            if (err) return;
            int n = (int)(hyp(s[2] - s[0], s[3] - s[1]) / 20.0), seen = 0;
            if (n < 1) n = 1;
            for (int i = 0; i <= n && !seen; i++)
                seen = visible(s[0] + (s[2] - s[0]) * i / n, s[1] + (s[3] - s[1]) * i / n, r);
            if (!seen) continue;
            near = seg_dist(px, py, s) <= threat + r;
            seg_near(px, py, s, &tx, &ty);
        } else {
            if (!visible(x, y, r)) continue;
            near = hyp(x - px, y - py) <= threat + r;
        }
        if (near) add(&A, e, tx, ty);
        else if (ext && passes_near(e, x, y)) add(&B, e, x, y);
    }
}

static void material_rows(int list) {
    static struct { int x, y, n; double sx, sy; } cell[MAX_OBJ];
    int n = 0;
    EACH(e, list) {
        double x, y;
        point(e, &x, &y);
        int cx = (int)floor(x / 150.0), cy = (int)floor(y / 150.0), z = 0;
        while (z < n && (cell[z].x != cx || cell[z].y != cy)) z++;
        if (z == n) {
            if (n == MAX_OBJ) { fail(E_SIZE); return; }
            memset(&cell[n++], 0, sizeof cell[0]);
            cell[z].x = cx;
            cell[z].y = cy;
        }
        cell[z].sx += x;
        cell[z].sy += y;
        cell[z].n++;
    }
    A.n = 0;
    for (int z = 0; z < n; z++) add(&A, cell[z].n, cell[z].sx / cell[z].n, cell[z].sy / cell[z].n);
    nearest(&A, 8);
    for (int k = 0; k < A.n; k++) row(A.o[k].x, A.o[k].y, 0, 0, 0, 8, 0)[6] = (float)(A.o[k].node / 10.0);
}

/* js: the text of a move message, js[len] must be 0. prev: direction of the previous decision. f: columns of the net
 * (32, 48, 51 or 69; 69 needs mlk_state_types first). threat: --threat-r. fruit: NULL or {radius, lowest and highest evolution
 * value}; a meca fruit the CPU would eat (policies.RLMove._fruit_goal) returns -E_FRUIT, the helper decides there in Python.
 * Writes at most 128 tokens to feat, cat, typ and {wave, number of allies or -1} to info. Returns the number of tokens or a
 * negative code. */
API int mlk_state(const char *js, size_t len, int prev, int f, double threat, const double *fruit, float *feat, int32_t *cat,
                  int32_t *typ, int32_t *info) {
    int enemies = -1, projectiles = -1, materials = -1, consumables = -1, births_info = -1, births = -1, neutrals = -1;
    int puddles = -1, allies = -1, player = -1, map = -1, self = -1, holes = -1, type = -1;
    double wave = 0, t_left = 0, fog_vis = 0;
    if (f != F_BASE && f != F_EXT && f != F_HOLE && (f != F_FULL || !n_names)) return -E_NET;
    n_node = err = n_tok = 0;
    P = js;
    End = js + len;
    Feat = feat;
    Cat = cat;
    Typ = typ;
    width = f;
    full = f == F_FULL;
    ext = f == F_EXT || full;
    hole = f == F_HOLE || full;
    parse_val(NULL, 0, 0);
    if (err) return -err;
    if (N[0].type != J_OBJ) return -E_JSON;
    fog = 0;
    int i = 1;
    for (int c = N[0].count; c--; i = N[i].next) {
        const char *k = N[i].key;
        int l = N[i].key_len;
        if (IS("enemies")) enemies = i;
        else if (IS("projectiles")) projectiles = i;
        else if (IS("materials")) materials = i;
        else if (IS("consumables")) consumables = i;
        else if (IS("births_info")) births_info = i;
        else if (IS("births")) births = i;
        else if (IS("neutrals")) neutrals = i;
        else if (IS("puddles")) puddles = i;
        else if (IS("allies")) allies = i;
        else if (IS("player")) player = i;
        else if (IS("map")) map = i;
        else if (IS("self_index")) self = i;
        else if (IS("holes")) holes = i;
        else if (IS("type")) type = i;
        else if (IS("wave")) wave = N[i].v;
        else if (IS("t_left")) t_left = N[i].v;
        else if (IS("fog_wave")) fog = truth(i);
        else if (IS("fog_vis")) fog_vis = N[i].v;
    }
    if (!is_str(type, KEY("move"))) return -E_TYPE;
    if (player < 0 || enemies < 0 || projectiles < 0 || materials < 0 || consumables < 0) return -E_FIELD;
    point(get(player, KEY("pos")), &px, &py);
    if (err) return -err;
    info[0] = (int32_t)clamp(wave, -1e9, 1e9);
    info[1] = allies < 0 ? -1 : arr_len(allies);

    double m[4] = {0, 0, 2048, 1536}, b[4] = {0, 0, 2048, 1536};
    if (truth(map)) {
        if (arr_len(map) != 4) return -E_FIELD;
        for (int k = 0; k < 4; k++) m[k] = el(map, k);
        if (m[2] > m[0]) memcpy(b, m, sizeof b);
    }
    memcpy(map_box, m, sizeof map_box);
    double x0 = b[0] - 96, y0 = b[1] - 192, x1 = b[2] + 96, y1 = b[3] + 96; /* kinematics.camera_rect */
    double cx = x1 - x0 <= 1920 ? (x0 + x1) / 2 : fmin(fmax(px, x0 + 960), x1 - 960);
    double cy = y1 - y0 <= 1080 ? (y0 + y1) / 2 : fmin(fmax(py, y0 + 540), y1 - 540);
    cam[0] = cx - 960;
    cam[1] = cy - 540;
    cam[2] = cx + 960;
    cam[3] = cy + 540;
    fog_r = 285.0 * (2.75 - 1.75 * fmin(or_def(wave, 1), 20) / 20.0) * (1.0 + fog_vis / 100.0);

    int weapons = get(player, KEY("weapons")), vel = get(player, KEY("vel"));
    double max_hp = fmax(or_def(num(get(player, KEY("max_hp"))), 1), 1), range = 0;
    EACH(w, weapons) range = fmax(range, num(get(w, KEY("max_range"))));
    float *q = row(px, py, el(vel, 0), el(vel, 1), or_def(num(get(player, KEY("r"))), 20.0), 0, 0);
    q[6] = (float)(num(get(player, KEY("hp"))) / max_hp);
    q[7] = (float)(max_hp / 100.0);
    q[8] = (float)(num(get(player, KEY("speed"))) / SCALE);
    q[9] = (float)num(get(player, KEY("iframes")));
    q[10] = (float)(num(get(player, KEY("armor"))) / 20.0);
    q[11] = (float)(num(get(player, KEY("dodge"))) / 100.0);
    q[12] = (float)((px - m[0]) / 1000.0);
    q[13] = (float)((m[2] - px) / 1000.0);
    q[14] = (float)((py - m[1]) / 1000.0);
    q[15] = (float)((m[3] - py) / 1000.0);
    q[16] = (float)(wave / 20.0);
    q[17] = (float)(t_left / 60.0);
    q[18] = (float)(range / SCALE);
    q[19] = (float)arr_len(allies);
    q[20] = (float)(arr_len(materials) / 50.0);
    q[21] = (float)(threat / SCALE);
    q[22] = (float)fog;
    q[23 + (prev >= 0 && prev < 9 ? prev : 0)] = 1;
    if (hole && truth(holes)) hole_cols(q + (full ? F_EXT : F_BASE), holes, player);
    if (full) { /* encode.player_full */
        q[F_FULL - 2] = (float)num(get(player, KEY("dodge")));
        q[F_FULL - 1] = (float)(fmin(num(get(player, KEY("hit_prot"))), 5.0) / 5.0);
    }

    split_enemies(enemies, b, threat);
    nearest(&A, 48);
    for (int k = 0; k < A.n; k++) enemy_row(&A.o[k], 1, self);
    nearest(&B, 48);
    for (int k = 0; k < B.n; k++) enemy_row(&B.o[k], 9, self);

    split_projectiles(projectiles, threat);
    if (err) return -err;
    nearest(&A, 24);
    for (int k = 0; k < A.n; k++) projectile_row(&A.o[k]);
    int room = 24 - A.n;
    if (room && B.n) {
        nearest(&B, room);
        for (int k = 0; k < B.n; k++) projectile_row(&B.o[k]);
    }

    A.n = 0;
    if (arr_len(births_info)) add_all(&A, births_info);
    else EACH(e, births) {
        double x, y;
        point(e, &x, &y);
        if (visible(x, y, 16.0)) add(&A, -1, x, y);
    }
    nearest(&A, 8);
    for (int k = 0; k < A.n; k++) {
        int e = A.o[k].node, kind = get(e, KEY("kind"));
        q = row(A.o[k].x, A.o[k].y, 0, 0, 0, 3, type_id(get(e, KEY("unit"))));
        q[6] = (float)num(get(e, KEY("t_left")));
        q[7] = (float)(is_str(kind, KEY("enemy")) || is_str(kind, KEY("boss")));
        q[8] = (float)truth(get(e, KEY("charmed")));
    }

    material_rows(materials);

    A.n = 0;
    EACH(e, puddles) {
        double x, y, r = num(get(e, KEY("r")));
        point(get(e, KEY("pos")), &x, &y);
        if (visible(x, y, r) && hyp(x - px, y - py) <= threat + r) add(&A, e, x, y);
    }
    nearest(&A, full ? 8 : 4);
    for (int k = 0; k < A.n; k++) {
        int e = A.o[k].node;
        q = row(A.o[k].x, A.o[k].y, 0, 0, num(get(e, KEY("r"))), 4, type_id(get(e, KEY("kind"))));
        q[6] = (float)(num(get(e, KEY("dmg"))) / 50.0);
        q[7] = (float)num(get(e, KEY("t_left")));
    }

    add_all(&A, neutrals);
    nearest(&A, 4);
    for (int k = 0; k < A.n; k++)
        row(A.o[k].x, A.o[k].y, 0, 0, 0, 5, 0)[6] = (float)(num(get(A.o[k].node, KEY("hits_left"))) / 10.0);

    add_all(&A, consumables);
    int evo = get(player, KEY("evo"));
    double v = num(get(evo, KEY("v")));
    if (fruit && truth(evo) && !is_str(get(evo, KEY("side")), KEY("dual")) && !truth(get(evo, KEY("mutant_only"))) &&
        fruit[1] <= v && v <= fruit[2])
        for (int k = 0; k < A.n; k++)
            if (is_str(get(A.o[k].node, KEY("type")), KEY("meca_consumable_fruit")) &&
                visible(A.o[k].x, A.o[k].y, 0) && hyp(A.o[k].x - px, A.o[k].y + 24.0 - py) <= fruit[0]) return -E_FRUIT;
    nearest(&A, 4);
    for (int k = 0; k < A.n; k++) row(A.o[k].x, A.o[k].y, 0, 0, 0, 6, type_id(get(A.o[k].node, KEY("type"))));

    A.n = 0;
    EACH(e, allies) {
        int p = get(e, KEY("pos"));
        double x, y;
        if (!truth(p)) continue;
        point(p, &x, &y);
        add(&A, e, x, y);
    }
    nearest(&A, 3);
    for (int k = 0; k < A.n; k++) {
        int e = A.o[k].node, alive = get(e, KEY("alive"));
        vel = get(e, KEY("vel"));
        q = row(A.o[k].x, A.o[k].y, el(vel, 0), el(vel, 1), 0, 7, 0);
        q[6] = (float)(num(get(e, KEY("hp"))) / fmax(or_def(num(get(e, KEY("max_hp"))), 1), 1));
        q[7] = (float)(alive < 0 || truth(alive));
    }
    return err ? -err : n_tok < MAX_TOK ? n_tok : MAX_TOK;
}

/* text of a move message -> direction 0-8 (the highest logit, the lower number on a tie) or a negative code of mlk_state */
API int mlk_state_move(const char *js, size_t len, int prev, int f, double threat, const double *fruit, float *logits,
                       int32_t *info) {
    static float feat[MAX_TOK * F_FULL];
    static int32_t cat[MAX_TOK], typ[MAX_TOK];
    float v;
    int n = mlk_state(js, len, prev, f, threat, fruit, feat, cat, typ, info), d = 0;
    if (n < 0) return n;
    if (mlk_forward_v(feat, cat, typ, n, logits, &v) != 0) return -E_NET;
    for (int a = 1; a < 9; a++)
        if (logits[a] > logits[d]) d = a;
    return d;
}
