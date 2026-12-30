// aldrise_q4_http.cpp — zero-dependency C++17 Qwen4 tokenizer + OpenAI HTTP/SSE server
// Talks directly to q4_engine over its Unix-domain binary IPC socket (--ipc-sock).
// Port of aldrise_dsv41/src/http_server.cpp adapted to the Qwen4-35B-A3B wire
// protocol and tokenizer/chat template used by server/server_ipc.py.

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <queue>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/un.h>
#include <unistd.h>
#include "q4_media_decode.h"
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace q4http {

// ============================================================================
// Unicode property tables (generated from Python unicodedata / regex \s)
// ============================================================================
namespace uni {

static const uint32_t kL[][2] = {
  {0x41,0x5A}, {0x61,0x7A}, {0xAA,0xAA}, {0xB5,0xB5}, {0xBA,0xBA}, {0xC0,0xD6}, {0xD8,0xF6}, {0xF8,0x2C1},
  {0x2C6,0x2D1}, {0x2E0,0x2E4}, {0x2EC,0x2EC}, {0x2EE,0x2EE}, {0x370,0x374}, {0x376,0x377}, {0x37A,0x37D}, {0x37F,0x37F},
  {0x386,0x386}, {0x388,0x38A}, {0x38C,0x38C}, {0x38E,0x3A1}, {0x3A3,0x3F5}, {0x3F7,0x481}, {0x48A,0x52F}, {0x531,0x556},
  {0x559,0x559}, {0x560,0x588}, {0x5D0,0x5EA}, {0x5EF,0x5F2}, {0x620,0x64A}, {0x66E,0x66F}, {0x671,0x6D3}, {0x6D5,0x6D5},
  {0x6E5,0x6E6}, {0x6EE,0x6EF}, {0x6FA,0x6FC}, {0x6FF,0x6FF}, {0x710,0x710}, {0x712,0x72F}, {0x74D,0x7A5}, {0x7B1,0x7B1},
  {0x7CA,0x7EA}, {0x7F4,0x7F5}, {0x7FA,0x7FA}, {0x800,0x815}, {0x81A,0x81A}, {0x824,0x824}, {0x828,0x828}, {0x840,0x858},
  {0x860,0x86A}, {0x870,0x887}, {0x889,0x88E}, {0x8A0,0x8C9}, {0x904,0x939}, {0x93D,0x93D}, {0x950,0x950}, {0x958,0x961},
  {0x971,0x980}, {0x985,0x98C}, {0x98F,0x990}, {0x993,0x9A8}, {0x9AA,0x9B0}, {0x9B2,0x9B2}, {0x9B6,0x9B9}, {0x9BD,0x9BD},
  {0x9CE,0x9CE}, {0x9DC,0x9DD}, {0x9DF,0x9E1}, {0x9F0,0x9F1}, {0x9FC,0x9FC}, {0xA05,0xA0A}, {0xA0F,0xA10}, {0xA13,0xA28},
  {0xA2A,0xA30}, {0xA32,0xA33}, {0xA35,0xA36}, {0xA38,0xA39}, {0xA59,0xA5C}, {0xA5E,0xA5E}, {0xA72,0xA74}, {0xA85,0xA8D},
  {0xA8F,0xA91}, {0xA93,0xAA8}, {0xAAA,0xAB0}, {0xAB2,0xAB3}, {0xAB5,0xAB9}, {0xABD,0xABD}, {0xAD0,0xAD0}, {0xAE0,0xAE1},
  {0xAF9,0xAF9}, {0xB05,0xB0C}, {0xB0F,0xB10}, {0xB13,0xB28}, {0xB2A,0xB30}, {0xB32,0xB33}, {0xB35,0xB39}, {0xB3D,0xB3D},
  {0xB5C,0xB5D}, {0xB5F,0xB61}, {0xB71,0xB71}, {0xB83,0xB83}, {0xB85,0xB8A}, {0xB8E,0xB90}, {0xB92,0xB95}, {0xB99,0xB9A},
  {0xB9C,0xB9C}, {0xB9E,0xB9F}, {0xBA3,0xBA4}, {0xBA8,0xBAA}, {0xBAE,0xBB9}, {0xBD0,0xBD0}, {0xC05,0xC0C}, {0xC0E,0xC10},
  {0xC12,0xC28}, {0xC2A,0xC39}, {0xC3D,0xC3D}, {0xC58,0xC5A}, {0xC5D,0xC5D}, {0xC60,0xC61}, {0xC80,0xC80}, {0xC85,0xC8C},
  {0xC8E,0xC90}, {0xC92,0xCA8}, {0xCAA,0xCB3}, {0xCB5,0xCB9}, {0xCBD,0xCBD}, {0xCDD,0xCDE}, {0xCE0,0xCE1}, {0xCF1,0xCF2},
  {0xD04,0xD0C}, {0xD0E,0xD10}, {0xD12,0xD3A}, {0xD3D,0xD3D}, {0xD4E,0xD4E}, {0xD54,0xD56}, {0xD5F,0xD61}, {0xD7A,0xD7F},
  {0xD85,0xD96}, {0xD9A,0xDB1}, {0xDB3,0xDBB}, {0xDBD,0xDBD}, {0xDC0,0xDC6}, {0xE01,0xE30}, {0xE32,0xE33}, {0xE40,0xE46},
  {0xE81,0xE82}, {0xE84,0xE84}, {0xE86,0xE8A}, {0xE8C,0xEA3}, {0xEA5,0xEA5}, {0xEA7,0xEB0}, {0xEB2,0xEB3}, {0xEBD,0xEBD},
  {0xEC0,0xEC4}, {0xEC6,0xEC6}, {0xEDC,0xEDF}, {0xF00,0xF00}, {0xF40,0xF47}, {0xF49,0xF6C}, {0xF88,0xF8C}, {0x1000,0x102A},
  {0x103F,0x103F}, {0x1050,0x1055}, {0x105A,0x105D}, {0x1061,0x1061}, {0x1065,0x1066}, {0x106E,0x1070}, {0x1075,0x1081}, {0x108E,0x108E},
  {0x10A0,0x10C5}, {0x10C7,0x10C7}, {0x10CD,0x10CD}, {0x10D0,0x10FA}, {0x10FC,0x1248}, {0x124A,0x124D}, {0x1250,0x1256}, {0x1258,0x1258},
  {0x125A,0x125D}, {0x1260,0x1288}, {0x128A,0x128D}, {0x1290,0x12B0}, {0x12B2,0x12B5}, {0x12B8,0x12BE}, {0x12C0,0x12C0}, {0x12C2,0x12C5},
  {0x12C8,0x12D6}, {0x12D8,0x1310}, {0x1312,0x1315}, {0x1318,0x135A}, {0x1380,0x138F}, {0x13A0,0x13F5}, {0x13F8,0x13FD}, {0x1401,0x166C},
  {0x166F,0x167F}, {0x1681,0x169A}, {0x16A0,0x16EA}, {0x16F1,0x16F8}, {0x1700,0x1711}, {0x171F,0x1731}, {0x1740,0x1751}, {0x1760,0x176C},
  {0x176E,0x1770}, {0x1780,0x17B3}, {0x17D7,0x17D7}, {0x17DC,0x17DC}, {0x1820,0x1878}, {0x1880,0x1884}, {0x1887,0x18A8}, {0x18AA,0x18AA},
  {0x18B0,0x18F5}, {0x1900,0x191E}, {0x1950,0x196D}, {0x1970,0x1974}, {0x1980,0x19AB}, {0x19B0,0x19C9}, {0x1A00,0x1A16}, {0x1A20,0x1A54},
  {0x1AA7,0x1AA7}, {0x1B05,0x1B33}, {0x1B45,0x1B4C}, {0x1B83,0x1BA0}, {0x1BAE,0x1BAF}, {0x1BBA,0x1BE5}, {0x1C00,0x1C23}, {0x1C4D,0x1C4F},
  {0x1C5A,0x1C7D}, {0x1C80,0x1C88}, {0x1C90,0x1CBA}, {0x1CBD,0x1CBF}, {0x1CE9,0x1CEC}, {0x1CEE,0x1CF3}, {0x1CF5,0x1CF6}, {0x1CFA,0x1CFA},
  {0x1D00,0x1DBF}, {0x1E00,0x1F15}, {0x1F18,0x1F1D}, {0x1F20,0x1F45}, {0x1F48,0x1F4D}, {0x1F50,0x1F57}, {0x1F59,0x1F59}, {0x1F5B,0x1F5B},
  {0x1F5D,0x1F5D}, {0x1F5F,0x1F7D}, {0x1F80,0x1FB4}, {0x1FB6,0x1FBC}, {0x1FBE,0x1FBE}, {0x1FC2,0x1FC4}, {0x1FC6,0x1FCC}, {0x1FD0,0x1FD3},
  {0x1FD6,0x1FDB}, {0x1FE0,0x1FEC}, {0x1FF2,0x1FF4}, {0x1FF6,0x1FFC}, {0x2071,0x2071}, {0x207F,0x207F}, {0x2090,0x209C}, {0x2102,0x2102},
  {0x2107,0x2107}, {0x210A,0x2113}, {0x2115,0x2115}, {0x2119,0x211D}, {0x2124,0x2124}, {0x2126,0x2126}, {0x2128,0x2128}, {0x212A,0x212D},
  {0x212F,0x2139}, {0x213C,0x213F}, {0x2145,0x2149}, {0x214E,0x214E}, {0x2183,0x2184}, {0x2C00,0x2CE4}, {0x2CEB,0x2CEE}, {0x2CF2,0x2CF3},
  {0x2D00,0x2D25}, {0x2D27,0x2D27}, {0x2D2D,0x2D2D}, {0x2D30,0x2D67}, {0x2D6F,0x2D6F}, {0x2D80,0x2D96}, {0x2DA0,0x2DA6}, {0x2DA8,0x2DAE},
  {0x2DB0,0x2DB6}, {0x2DB8,0x2DBE}, {0x2DC0,0x2DC6}, {0x2DC8,0x2DCE}, {0x2DD0,0x2DD6}, {0x2DD8,0x2DDE}, {0x2E2F,0x2E2F}, {0x3005,0x3006},
  {0x3031,0x3035}, {0x303B,0x303C}, {0x3041,0x3096}, {0x309D,0x309F}, {0x30A1,0x30FA}, {0x30FC,0x30FF}, {0x3105,0x312F}, {0x3131,0x318E},
  {0x31A0,0x31BF}, {0x31F0,0x31FF}, {0x3400,0x4DBF}, {0x4E00,0xA48C}, {0xA4D0,0xA4FD}, {0xA500,0xA60C}, {0xA610,0xA61F}, {0xA62A,0xA62B},
  {0xA640,0xA66E}, {0xA67F,0xA69D}, {0xA6A0,0xA6E5}, {0xA717,0xA71F}, {0xA722,0xA788}, {0xA78B,0xA7CA}, {0xA7D0,0xA7D1}, {0xA7D3,0xA7D3},
  {0xA7D5,0xA7D9}, {0xA7F2,0xA801}, {0xA803,0xA805}, {0xA807,0xA80A}, {0xA80C,0xA822}, {0xA840,0xA873}, {0xA882,0xA8B3}, {0xA8F2,0xA8F7},
  {0xA8FB,0xA8FB}, {0xA8FD,0xA8FE}, {0xA90A,0xA925}, {0xA930,0xA946}, {0xA960,0xA97C}, {0xA984,0xA9B2}, {0xA9CF,0xA9CF}, {0xA9E0,0xA9E4},
  {0xA9E6,0xA9EF}, {0xA9FA,0xA9FE}, {0xAA00,0xAA28}, {0xAA40,0xAA42}, {0xAA44,0xAA4B}, {0xAA60,0xAA76}, {0xAA7A,0xAA7A}, {0xAA7E,0xAAAF},
  {0xAAB1,0xAAB1}, {0xAAB5,0xAAB6}, {0xAAB9,0xAABD}, {0xAAC0,0xAAC0}, {0xAAC2,0xAAC2}, {0xAADB,0xAADD}, {0xAAE0,0xAAEA}, {0xAAF2,0xAAF4},
  {0xAB01,0xAB06}, {0xAB09,0xAB0E}, {0xAB11,0xAB16}, {0xAB20,0xAB26}, {0xAB28,0xAB2E}, {0xAB30,0xAB5A}, {0xAB5C,0xAB69}, {0xAB70,0xABE2},
  {0xAC00,0xD7A3}, {0xD7B0,0xD7C6}, {0xD7CB,0xD7FB}, {0xF900,0xFA6D}, {0xFA70,0xFAD9}, {0xFB00,0xFB06}, {0xFB13,0xFB17}, {0xFB1D,0xFB1D},
  {0xFB1F,0xFB28}, {0xFB2A,0xFB36}, {0xFB38,0xFB3C}, {0xFB3E,0xFB3E}, {0xFB40,0xFB41}, {0xFB43,0xFB44}, {0xFB46,0xFBB1}, {0xFBD3,0xFD3D},
  {0xFD50,0xFD8F}, {0xFD92,0xFDC7}, {0xFDF0,0xFDFB}, {0xFE70,0xFE74}, {0xFE76,0xFEFC}, {0xFF21,0xFF3A}, {0xFF41,0xFF5A}, {0xFF66,0xFFBE},
  {0xFFC2,0xFFC7}, {0xFFCA,0xFFCF}, {0xFFD2,0xFFD7}, {0xFFDA,0xFFDC}, {0x10000,0x1000B}, {0x1000D,0x10026}, {0x10028,0x1003A}, {0x1003C,0x1003D},
  {0x1003F,0x1004D}, {0x10050,0x1005D}, {0x10080,0x100FA}, {0x10280,0x1029C}, {0x102A0,0x102D0}, {0x10300,0x1031F}, {0x1032D,0x10340}, {0x10342,0x10349},
  {0x10350,0x10375}, {0x10380,0x1039D}, {0x103A0,0x103C3}, {0x103C8,0x103CF}, {0x10400,0x1049D}, {0x104B0,0x104D3}, {0x104D8,0x104FB}, {0x10500,0x10527},
  {0x10530,0x10563}, {0x10570,0x1057A}, {0x1057C,0x1058A}, {0x1058C,0x10592}, {0x10594,0x10595}, {0x10597,0x105A1}, {0x105A3,0x105B1}, {0x105B3,0x105B9},
  {0x105BB,0x105BC}, {0x10600,0x10736}, {0x10740,0x10755}, {0x10760,0x10767}, {0x10780,0x10785}, {0x10787,0x107B0}, {0x107B2,0x107BA}, {0x10800,0x10805},
  {0x10808,0x10808}, {0x1080A,0x10835}, {0x10837,0x10838}, {0x1083C,0x1083C}, {0x1083F,0x10855}, {0x10860,0x10876}, {0x10880,0x1089E}, {0x108E0,0x108F2},
  {0x108F4,0x108F5}, {0x10900,0x10915}, {0x10920,0x10939}, {0x10980,0x109B7}, {0x109BE,0x109BF}, {0x10A00,0x10A00}, {0x10A10,0x10A13}, {0x10A15,0x10A17},
  {0x10A19,0x10A35}, {0x10A60,0x10A7C}, {0x10A80,0x10A9C}, {0x10AC0,0x10AC7}, {0x10AC9,0x10AE4}, {0x10B00,0x10B35}, {0x10B40,0x10B55}, {0x10B60,0x10B72},
  {0x10B80,0x10B91}, {0x10C00,0x10C48}, {0x10C80,0x10CB2}, {0x10CC0,0x10CF2}, {0x10D00,0x10D23}, {0x10E80,0x10EA9}, {0x10EB0,0x10EB1}, {0x10F00,0x10F1C},
  {0x10F27,0x10F27}, {0x10F30,0x10F45}, {0x10F70,0x10F81}, {0x10FB0,0x10FC4}, {0x10FE0,0x10FF6}, {0x11003,0x11037}, {0x11071,0x11072}, {0x11075,0x11075},
  {0x11083,0x110AF}, {0x110D0,0x110E8}, {0x11103,0x11126}, {0x11144,0x11144}, {0x11147,0x11147}, {0x11150,0x11172}, {0x11176,0x11176}, {0x11183,0x111B2},
  {0x111C1,0x111C4}, {0x111DA,0x111DA}, {0x111DC,0x111DC}, {0x11200,0x11211}, {0x11213,0x1122B}, {0x1123F,0x11240}, {0x11280,0x11286}, {0x11288,0x11288},
  {0x1128A,0x1128D}, {0x1128F,0x1129D}, {0x1129F,0x112A8}, {0x112B0,0x112DE}, {0x11305,0x1130C}, {0x1130F,0x11310}, {0x11313,0x11328}, {0x1132A,0x11330},
  {0x11332,0x11333}, {0x11335,0x11339}, {0x1133D,0x1133D}, {0x11350,0x11350}, {0x1135D,0x11361}, {0x11400,0x11434}, {0x11447,0x1144A}, {0x1145F,0x11461},
  {0x11480,0x114AF}, {0x114C4,0x114C5}, {0x114C7,0x114C7}, {0x11580,0x115AE}, {0x115D8,0x115DB}, {0x11600,0x1162F}, {0x11644,0x11644}, {0x11680,0x116AA},
  {0x116B8,0x116B8}, {0x11700,0x1171A}, {0x11740,0x11746}, {0x11800,0x1182B}, {0x118A0,0x118DF}, {0x118FF,0x11906}, {0x11909,0x11909}, {0x1190C,0x11913},
  {0x11915,0x11916}, {0x11918,0x1192F}, {0x1193F,0x1193F}, {0x11941,0x11941}, {0x119A0,0x119A7}, {0x119AA,0x119D0}, {0x119E1,0x119E1}, {0x119E3,0x119E3},
  {0x11A00,0x11A00}, {0x11A0B,0x11A32}, {0x11A3A,0x11A3A}, {0x11A50,0x11A50}, {0x11A5C,0x11A89}, {0x11A9D,0x11A9D}, {0x11AB0,0x11AF8}, {0x11C00,0x11C08},
  {0x11C0A,0x11C2E}, {0x11C40,0x11C40}, {0x11C72,0x11C8F}, {0x11D00,0x11D06}, {0x11D08,0x11D09}, {0x11D0B,0x11D30}, {0x11D46,0x11D46}, {0x11D60,0x11D65},
  {0x11D67,0x11D68}, {0x11D6A,0x11D89}, {0x11D98,0x11D98}, {0x11EE0,0x11EF2}, {0x11F02,0x11F02}, {0x11F04,0x11F10}, {0x11F12,0x11F33}, {0x11FB0,0x11FB0},
  {0x12000,0x12399}, {0x12480,0x12543}, {0x12F90,0x12FF0}, {0x13000,0x1342F}, {0x13441,0x13446}, {0x14400,0x14646}, {0x16800,0x16A38}, {0x16A40,0x16A5E},
  {0x16A70,0x16ABE}, {0x16AD0,0x16AED}, {0x16B00,0x16B2F}, {0x16B40,0x16B43}, {0x16B63,0x16B77}, {0x16B7D,0x16B8F}, {0x16E40,0x16E7F}, {0x16F00,0x16F4A},
  {0x16F50,0x16F50}, {0x16F93,0x16F9F}, {0x16FE0,0x16FE1}, {0x16FE3,0x16FE3}, {0x17000,0x187F7}, {0x18800,0x18CD5}, {0x18D00,0x18D08}, {0x1AFF0,0x1AFF3},
  {0x1AFF5,0x1AFFB}, {0x1AFFD,0x1AFFE}, {0x1B000,0x1B122}, {0x1B132,0x1B132}, {0x1B150,0x1B152}, {0x1B155,0x1B155}, {0x1B164,0x1B167}, {0x1B170,0x1B2FB},
  {0x1BC00,0x1BC6A}, {0x1BC70,0x1BC7C}, {0x1BC80,0x1BC88}, {0x1BC90,0x1BC99}, {0x1D400,0x1D454}, {0x1D456,0x1D49C}, {0x1D49E,0x1D49F}, {0x1D4A2,0x1D4A2},
  {0x1D4A5,0x1D4A6}, {0x1D4A9,0x1D4AC}, {0x1D4AE,0x1D4B9}, {0x1D4BB,0x1D4BB}, {0x1D4BD,0x1D4C3}, {0x1D4C5,0x1D505}, {0x1D507,0x1D50A}, {0x1D50D,0x1D514},
  {0x1D516,0x1D51C}, {0x1D51E,0x1D539}, {0x1D53B,0x1D53E}, {0x1D540,0x1D544}, {0x1D546,0x1D546}, {0x1D54A,0x1D550}, {0x1D552,0x1D6A5}, {0x1D6A8,0x1D6C0},
  {0x1D6C2,0x1D6DA}, {0x1D6DC,0x1D6FA}, {0x1D6FC,0x1D714}, {0x1D716,0x1D734}, {0x1D736,0x1D74E}, {0x1D750,0x1D76E}, {0x1D770,0x1D788}, {0x1D78A,0x1D7A8},
  {0x1D7AA,0x1D7C2}, {0x1D7C4,0x1D7CB}, {0x1DF00,0x1DF1E}, {0x1DF25,0x1DF2A}, {0x1E030,0x1E06D}, {0x1E100,0x1E12C}, {0x1E137,0x1E13D}, {0x1E14E,0x1E14E},
  {0x1E290,0x1E2AD}, {0x1E2C0,0x1E2EB}, {0x1E4D0,0x1E4EB}, {0x1E7E0,0x1E7E6}, {0x1E7E8,0x1E7EB}, {0x1E7ED,0x1E7EE}, {0x1E7F0,0x1E7FE}, {0x1E800,0x1E8C4},
  {0x1E900,0x1E943}, {0x1E94B,0x1E94B}, {0x1EE00,0x1EE03}, {0x1EE05,0x1EE1F}, {0x1EE21,0x1EE22}, {0x1EE24,0x1EE24}, {0x1EE27,0x1EE27}, {0x1EE29,0x1EE32},
  {0x1EE34,0x1EE37}, {0x1EE39,0x1EE39}, {0x1EE3B,0x1EE3B}, {0x1EE42,0x1EE42}, {0x1EE47,0x1EE47}, {0x1EE49,0x1EE49}, {0x1EE4B,0x1EE4B}, {0x1EE4D,0x1EE4F},
  {0x1EE51,0x1EE52}, {0x1EE54,0x1EE54}, {0x1EE57,0x1EE57}, {0x1EE59,0x1EE59}, {0x1EE5B,0x1EE5B}, {0x1EE5D,0x1EE5D}, {0x1EE5F,0x1EE5F}, {0x1EE61,0x1EE62},
  {0x1EE64,0x1EE64}, {0x1EE67,0x1EE6A}, {0x1EE6C,0x1EE72}, {0x1EE74,0x1EE77}, {0x1EE79,0x1EE7C}, {0x1EE7E,0x1EE7E}, {0x1EE80,0x1EE89}, {0x1EE8B,0x1EE9B},
  {0x1EEA1,0x1EEA3}, {0x1EEA5,0x1EEA9}, {0x1EEAB,0x1EEBB}, {0x20000,0x2A6DF}, {0x2A700,0x2B739}, {0x2B740,0x2B81D}, {0x2B820,0x2CEA1}, {0x2CEB0,0x2EBE0},
  {0x2F800,0x2FA1D}, {0x30000,0x3134A}, {0x31350,0x323AF},
};
static const uint32_t kM[][2] = {
  {0x300,0x36F}, {0x483,0x489}, {0x591,0x5BD}, {0x5BF,0x5BF}, {0x5C1,0x5C2}, {0x5C4,0x5C5}, {0x5C7,0x5C7}, {0x610,0x61A},
  {0x64B,0x65F}, {0x670,0x670}, {0x6D6,0x6DC}, {0x6DF,0x6E4}, {0x6E7,0x6E8}, {0x6EA,0x6ED}, {0x711,0x711}, {0x730,0x74A},
  {0x7A6,0x7B0}, {0x7EB,0x7F3}, {0x7FD,0x7FD}, {0x816,0x819}, {0x81B,0x823}, {0x825,0x827}, {0x829,0x82D}, {0x859,0x85B},
  {0x898,0x89F}, {0x8CA,0x8E1}, {0x8E3,0x903}, {0x93A,0x93C}, {0x93E,0x94F}, {0x951,0x957}, {0x962,0x963}, {0x981,0x983},
  {0x9BC,0x9BC}, {0x9BE,0x9C4}, {0x9C7,0x9C8}, {0x9CB,0x9CD}, {0x9D7,0x9D7}, {0x9E2,0x9E3}, {0x9FE,0x9FE}, {0xA01,0xA03},
  {0xA3C,0xA3C}, {0xA3E,0xA42}, {0xA47,0xA48}, {0xA4B,0xA4D}, {0xA51,0xA51}, {0xA70,0xA71}, {0xA75,0xA75}, {0xA81,0xA83},
  {0xABC,0xABC}, {0xABE,0xAC5}, {0xAC7,0xAC9}, {0xACB,0xACD}, {0xAE2,0xAE3}, {0xAFA,0xAFF}, {0xB01,0xB03}, {0xB3C,0xB3C},
  {0xB3E,0xB44}, {0xB47,0xB48}, {0xB4B,0xB4D}, {0xB55,0xB57}, {0xB62,0xB63}, {0xB82,0xB82}, {0xBBE,0xBC2}, {0xBC6,0xBC8},
  {0xBCA,0xBCD}, {0xBD7,0xBD7}, {0xC00,0xC04}, {0xC3C,0xC3C}, {0xC3E,0xC44}, {0xC46,0xC48}, {0xC4A,0xC4D}, {0xC55,0xC56},
  {0xC62,0xC63}, {0xC81,0xC83}, {0xCBC,0xCBC}, {0xCBE,0xCC4}, {0xCC6,0xCC8}, {0xCCA,0xCCD}, {0xCD5,0xCD6}, {0xCE2,0xCE3},
  {0xCF3,0xCF3}, {0xD00,0xD03}, {0xD3B,0xD3C}, {0xD3E,0xD44}, {0xD46,0xD48}, {0xD4A,0xD4D}, {0xD57,0xD57}, {0xD62,0xD63},
  {0xD81,0xD83}, {0xDCA,0xDCA}, {0xDCF,0xDD4}, {0xDD6,0xDD6}, {0xDD8,0xDDF}, {0xDF2,0xDF3}, {0xE31,0xE31}, {0xE34,0xE3A},
  {0xE47,0xE4E}, {0xEB1,0xEB1}, {0xEB4,0xEBC}, {0xEC8,0xECE}, {0xF18,0xF19}, {0xF35,0xF35}, {0xF37,0xF37}, {0xF39,0xF39},
  {0xF3E,0xF3F}, {0xF71,0xF84}, {0xF86,0xF87}, {0xF8D,0xF97}, {0xF99,0xFBC}, {0xFC6,0xFC6}, {0x102B,0x103E}, {0x1056,0x1059},
  {0x105E,0x1060}, {0x1062,0x1064}, {0x1067,0x106D}, {0x1071,0x1074}, {0x1082,0x108D}, {0x108F,0x108F}, {0x109A,0x109D}, {0x135D,0x135F},
  {0x1712,0x1715}, {0x1732,0x1734}, {0x1752,0x1753}, {0x1772,0x1773}, {0x17B4,0x17D3}, {0x17DD,0x17DD}, {0x180B,0x180D}, {0x180F,0x180F},
  {0x1885,0x1886}, {0x18A9,0x18A9}, {0x1920,0x192B}, {0x1930,0x193B}, {0x1A17,0x1A1B}, {0x1A55,0x1A5E}, {0x1A60,0x1A7C}, {0x1A7F,0x1A7F},
  {0x1AB0,0x1ACE}, {0x1B00,0x1B04}, {0x1B34,0x1B44}, {0x1B6B,0x1B73}, {0x1B80,0x1B82}, {0x1BA1,0x1BAD}, {0x1BE6,0x1BF3}, {0x1C24,0x1C37},
  {0x1CD0,0x1CD2}, {0x1CD4,0x1CE8}, {0x1CED,0x1CED}, {0x1CF4,0x1CF4}, {0x1CF7,0x1CF9}, {0x1DC0,0x1DFF}, {0x20D0,0x20F0}, {0x2CEF,0x2CF1},
  {0x2D7F,0x2D7F}, {0x2DE0,0x2DFF}, {0x302A,0x302F}, {0x3099,0x309A}, {0xA66F,0xA672}, {0xA674,0xA67D}, {0xA69E,0xA69F}, {0xA6F0,0xA6F1},
  {0xA802,0xA802}, {0xA806,0xA806}, {0xA80B,0xA80B}, {0xA823,0xA827}, {0xA82C,0xA82C}, {0xA880,0xA881}, {0xA8B4,0xA8C5}, {0xA8E0,0xA8F1},
  {0xA8FF,0xA8FF}, {0xA926,0xA92D}, {0xA947,0xA953}, {0xA980,0xA983}, {0xA9B3,0xA9C0}, {0xA9E5,0xA9E5}, {0xAA29,0xAA36}, {0xAA43,0xAA43},
  {0xAA4C,0xAA4D}, {0xAA7B,0xAA7D}, {0xAAB0,0xAAB0}, {0xAAB2,0xAAB4}, {0xAAB7,0xAAB8}, {0xAABE,0xAABF}, {0xAAC1,0xAAC1}, {0xAAEB,0xAAEF},
  {0xAAF5,0xAAF6}, {0xABE3,0xABEA}, {0xABEC,0xABED}, {0xFB1E,0xFB1E}, {0xFE00,0xFE0F}, {0xFE20,0xFE2F}, {0x101FD,0x101FD}, {0x102E0,0x102E0},
  {0x10376,0x1037A}, {0x10A01,0x10A03}, {0x10A05,0x10A06}, {0x10A0C,0x10A0F}, {0x10A38,0x10A3A}, {0x10A3F,0x10A3F}, {0x10AE5,0x10AE6}, {0x10D24,0x10D27},
  {0x10EAB,0x10EAC}, {0x10EFD,0x10EFF}, {0x10F46,0x10F50}, {0x10F82,0x10F85}, {0x11000,0x11002}, {0x11038,0x11046}, {0x11070,0x11070}, {0x11073,0x11074},
  {0x1107F,0x11082}, {0x110B0,0x110BA}, {0x110C2,0x110C2}, {0x11100,0x11102}, {0x11127,0x11134}, {0x11145,0x11146}, {0x11173,0x11173}, {0x11180,0x11182},
  {0x111B3,0x111C0}, {0x111C9,0x111CC}, {0x111CE,0x111CF}, {0x1122C,0x11237}, {0x1123E,0x1123E}, {0x11241,0x11241}, {0x112DF,0x112EA}, {0x11300,0x11303},
  {0x1133B,0x1133C}, {0x1133E,0x11344}, {0x11347,0x11348}, {0x1134B,0x1134D}, {0x11357,0x11357}, {0x11362,0x11363}, {0x11366,0x1136C}, {0x11370,0x11374},
  {0x11435,0x11446}, {0x1145E,0x1145E}, {0x114B0,0x114C3}, {0x115AF,0x115B5}, {0x115B8,0x115C0}, {0x115DC,0x115DD}, {0x11630,0x11640}, {0x116AB,0x116B7},
  {0x1171D,0x1172B}, {0x1182C,0x1183A}, {0x11930,0x11935}, {0x11937,0x11938}, {0x1193B,0x1193E}, {0x11940,0x11940}, {0x11942,0x11943}, {0x119D1,0x119D7},
  {0x119DA,0x119E0}, {0x119E4,0x119E4}, {0x11A01,0x11A0A}, {0x11A33,0x11A39}, {0x11A3B,0x11A3E}, {0x11A47,0x11A47}, {0x11A51,0x11A5B}, {0x11A8A,0x11A99},
  {0x11C2F,0x11C36}, {0x11C38,0x11C3F}, {0x11C92,0x11CA7}, {0x11CA9,0x11CB6}, {0x11D31,0x11D36}, {0x11D3A,0x11D3A}, {0x11D3C,0x11D3D}, {0x11D3F,0x11D45},
  {0x11D47,0x11D47}, {0x11D8A,0x11D8E}, {0x11D90,0x11D91}, {0x11D93,0x11D97}, {0x11EF3,0x11EF6}, {0x11F00,0x11F01}, {0x11F03,0x11F03}, {0x11F34,0x11F3A},
  {0x11F3E,0x11F42}, {0x13440,0x13440}, {0x13447,0x13455}, {0x16AF0,0x16AF4}, {0x16B30,0x16B36}, {0x16F4F,0x16F4F}, {0x16F51,0x16F87}, {0x16F8F,0x16F92},
  {0x16FE4,0x16FE4}, {0x16FF0,0x16FF1}, {0x1BC9D,0x1BC9E}, {0x1CF00,0x1CF2D}, {0x1CF30,0x1CF46}, {0x1D165,0x1D169}, {0x1D16D,0x1D172}, {0x1D17B,0x1D182},
  {0x1D185,0x1D18B}, {0x1D1AA,0x1D1AD}, {0x1D242,0x1D244}, {0x1DA00,0x1DA36}, {0x1DA3B,0x1DA6C}, {0x1DA75,0x1DA75}, {0x1DA84,0x1DA84}, {0x1DA9B,0x1DA9F},
  {0x1DAA1,0x1DAAF}, {0x1E000,0x1E006}, {0x1E008,0x1E018}, {0x1E01B,0x1E021}, {0x1E023,0x1E024}, {0x1E026,0x1E02A}, {0x1E08F,0x1E08F}, {0x1E130,0x1E136},
  {0x1E2AE,0x1E2AE}, {0x1E2EC,0x1E2EF}, {0x1E4EC,0x1E4EF}, {0x1E8D0,0x1E8D6}, {0x1E944,0x1E94A}, {0xE0100,0xE01EF},
};
static const uint32_t kN[][2] = {
  {0x30,0x39}, {0xB2,0xB3}, {0xB9,0xB9}, {0xBC,0xBE}, {0x660,0x669}, {0x6F0,0x6F9}, {0x7C0,0x7C9}, {0x966,0x96F},
  {0x9E6,0x9EF}, {0x9F4,0x9F9}, {0xA66,0xA6F}, {0xAE6,0xAEF}, {0xB66,0xB6F}, {0xB72,0xB77}, {0xBE6,0xBF2}, {0xC66,0xC6F},
  {0xC78,0xC7E}, {0xCE6,0xCEF}, {0xD58,0xD5E}, {0xD66,0xD78}, {0xDE6,0xDEF}, {0xE50,0xE59}, {0xED0,0xED9}, {0xF20,0xF33},
  {0x1040,0x1049}, {0x1090,0x1099}, {0x1369,0x137C}, {0x16EE,0x16F0}, {0x17E0,0x17E9}, {0x17F0,0x17F9}, {0x1810,0x1819}, {0x1946,0x194F},
  {0x19D0,0x19DA}, {0x1A80,0x1A89}, {0x1A90,0x1A99}, {0x1B50,0x1B59}, {0x1BB0,0x1BB9}, {0x1C40,0x1C49}, {0x1C50,0x1C59}, {0x2070,0x2070},
  {0x2074,0x2079}, {0x2080,0x2089}, {0x2150,0x2182}, {0x2185,0x2189}, {0x2460,0x249B}, {0x24EA,0x24FF}, {0x2776,0x2793}, {0x2CFD,0x2CFD},
  {0x3007,0x3007}, {0x3021,0x3029}, {0x3038,0x303A}, {0x3192,0x3195}, {0x3220,0x3229}, {0x3248,0x324F}, {0x3251,0x325F}, {0x3280,0x3289},
  {0x32B1,0x32BF}, {0xA620,0xA629}, {0xA6E6,0xA6EF}, {0xA830,0xA835}, {0xA8D0,0xA8D9}, {0xA900,0xA909}, {0xA9D0,0xA9D9}, {0xA9F0,0xA9F9},
  {0xAA50,0xAA59}, {0xABF0,0xABF9}, {0xFF10,0xFF19}, {0x10107,0x10133}, {0x10140,0x10178}, {0x1018A,0x1018B}, {0x102E1,0x102FB}, {0x10320,0x10323},
  {0x10341,0x10341}, {0x1034A,0x1034A}, {0x103D1,0x103D5}, {0x104A0,0x104A9}, {0x10858,0x1085F}, {0x10879,0x1087F}, {0x108A7,0x108AF}, {0x108FB,0x108FF},
  {0x10916,0x1091B}, {0x109BC,0x109BD}, {0x109C0,0x109CF}, {0x109D2,0x109FF}, {0x10A40,0x10A48}, {0x10A7D,0x10A7E}, {0x10A9D,0x10A9F}, {0x10AEB,0x10AEF},
  {0x10B58,0x10B5F}, {0x10B78,0x10B7F}, {0x10BA9,0x10BAF}, {0x10CFA,0x10CFF}, {0x10D30,0x10D39}, {0x10E60,0x10E7E}, {0x10F1D,0x10F26}, {0x10F51,0x10F54},
  {0x10FC5,0x10FCB}, {0x11052,0x1106F}, {0x110F0,0x110F9}, {0x11136,0x1113F}, {0x111D0,0x111D9}, {0x111E1,0x111F4}, {0x112F0,0x112F9}, {0x11450,0x11459},
  {0x114D0,0x114D9}, {0x11650,0x11659}, {0x116C0,0x116C9}, {0x11730,0x1173B}, {0x118E0,0x118F2}, {0x11950,0x11959}, {0x11C50,0x11C6C}, {0x11D50,0x11D59},
  {0x11DA0,0x11DA9}, {0x11F50,0x11F59}, {0x11FC0,0x11FD4}, {0x12400,0x1246E}, {0x16A60,0x16A69}, {0x16AC0,0x16AC9}, {0x16B50,0x16B59}, {0x16B5B,0x16B61},
  {0x16E80,0x16E96}, {0x1D2C0,0x1D2D3}, {0x1D2E0,0x1D2F3}, {0x1D360,0x1D378}, {0x1D7CE,0x1D7FF}, {0x1E140,0x1E149}, {0x1E2F0,0x1E2F9}, {0x1E4F0,0x1E4F9},
  {0x1E8C7,0x1E8CF}, {0x1E950,0x1E959}, {0x1EC71,0x1ECAB}, {0x1ECAD,0x1ECAF}, {0x1ECB1,0x1ECB4}, {0x1ED01,0x1ED2D}, {0x1ED2F,0x1ED3D}, {0x1F100,0x1F10C},
  {0x1FBF0,0x1FBF9},
};
static const uint32_t kWS[][2] = {
  {0x9,0xD}, {0x20,0x20}, {0x85,0x85}, {0xA0,0xA0}, {0x1680,0x1680}, {0x2000,0x200A}, {0x2028,0x2029}, {0x202F,0x202F},
  {0x205F,0x205F}, {0x3000,0x3000},
};

template <size_t N>
static inline bool in_ranges(const uint32_t (&r)[N][2], uint32_t cp) {
    size_t lo = 0, hi = N;
    while (lo < hi) {
        size_t mid = (lo + hi) >> 1;
        if (cp < r[mid][0]) hi = mid;
        else if (cp > r[mid][1]) lo = mid + 1;
        else return true;
    }
    return false;
}
static inline bool is_L(uint32_t cp) { return cp < 0x80 ? ((cp >= 65 && cp <= 90) || (cp >= 97 && cp <= 122)) : in_ranges(kL, cp); }
static inline bool is_M(uint32_t cp) { return cp >= 0x300 && in_ranges(kM, cp); }
static inline bool is_N(uint32_t cp) { return cp < 0x80 ? (cp >= 48 && cp <= 57) : in_ranges(kN, cp); }
static inline bool is_space(uint32_t cp) { return cp < 0x80 ? (cp == ' ' || (cp >= 9 && cp <= 13)) : in_ranges(kWS, cp); }
static inline bool is_ascii_alpha(uint32_t cp) { return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z'); }

} // namespace uni

// ============================================================================
// UTF-8 helpers
// ============================================================================
static inline size_t utf8_decode_ptr(const char* s, size_t n, size_t i, uint32_t& cp) {
    if (i >= n) { cp = 0; return 0; }
    unsigned char b0 = (unsigned char)s[i];
    if (b0 < 0x80) { cp = b0; return 1; }
    if ((b0 & 0xE0) == 0xC0 && i + 1 < n) {
        unsigned char b1 = (unsigned char)s[i + 1];
        if ((b1 & 0xC0) == 0x80) { cp = ((uint32_t)(b0 & 0x1F) << 6) | (uint32_t)(b1 & 0x3F); return 2; }
    } else if ((b0 & 0xF0) == 0xE0 && i + 2 < n) {
        unsigned char b1 = (unsigned char)s[i + 1], b2 = (unsigned char)s[i + 2];
        if ((b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80) {
            cp = ((uint32_t)(b0 & 0x0F) << 12) | ((uint32_t)(b1 & 0x3F) << 6) | (uint32_t)(b2 & 0x3F);
            return 3;
        }
    } else if ((b0 & 0xF8) == 0xF0 && i + 3 < n) {
        unsigned char b1 = (unsigned char)s[i + 1], b2 = (unsigned char)s[i + 2], b3 = (unsigned char)s[i + 3];
        if ((b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80 && (b3 & 0xC0) == 0x80) {
            cp = ((uint32_t)(b0 & 0x07) << 18) | ((uint32_t)(b1 & 0x3F) << 12) |
                 ((uint32_t)(b2 & 0x3F) << 6) | (uint32_t)(b3 & 0x3F);
            return 4;
        }
    }
    cp = b0;
    return 1;
}

static inline size_t utf8_decode_at(const std::string& s, size_t i, uint32_t& cp) {
    return utf8_decode_ptr(s.data(), s.size(), i, cp);
}

static inline void append_int32_fast(std::string& out, int32_t v) {
    char buf[16];
    uint32_t u;
    char* p = buf + sizeof(buf);
    if (v < 0) {
        u = (uint32_t)(-(int64_t)v);
    } else {
        u = (uint32_t)v;
    }
    do {
        *--p = (char)('0' + (u % 10u));
        u /= 10u;
    } while (u != 0u);
    if (v < 0) *--p = '-';
    out.append(p, (size_t)(buf + sizeof(buf) - p));
}

static inline void utf8_append(std::string& out, uint32_t cp) {
    if (cp <= 0x7F) out.push_back((char)cp);
    else if (cp <= 0x7FF) {
        out.push_back((char)(0xC0 | (cp >> 6)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
        out.push_back((char)(0xE0 | (cp >> 12)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else {
        out.push_back((char)(0xF0 | (cp >> 18)));
        out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    }
}

// Decode UTF-8 bytes with U+FFFD replacement (Python bytes.decode('utf-8','replace') compatible maximal-subpart behavior).
static std::string utf8_decode_replace(const std::string& in) {
    std::string out;
    out.reserve(in.size());
    const unsigned char* p = (const unsigned char*)in.data();
    size_t n = in.size();
    size_t i = 0;
    auto emit_fffd = [&]() { out += "\xEF\xBF\xBD"; };
    while (i < n) {
        unsigned char b0 = p[i];
        if (b0 < 0x80) { out.push_back((char)b0); ++i; continue; }
        int need = 0;
        unsigned char lo = 0x80, hi = 0xBF;
        uint32_t cp = 0;
        if (b0 >= 0xC2 && b0 <= 0xDF) { need = 1; cp = b0 & 0x1F; }
        else if (b0 >= 0xE0 && b0 <= 0xEF) {
            need = 2; cp = b0 & 0x0F;
            if (b0 == 0xE0) lo = 0xA0;
            else if (b0 == 0xED) hi = 0x9F;
        } else if (b0 >= 0xF0 && b0 <= 0xF4) {
            need = 3; cp = b0 & 0x07;
            if (b0 == 0xF0) lo = 0x90;
            else if (b0 == 0xF4) hi = 0x8F;
        } else {
            emit_fffd(); ++i; continue;
        }
        size_t j = i + 1;
        int got = 0;
        bool bad = false;
        while (got < need) {
            if (j >= n) { bad = true; break; }
            unsigned char b = p[j];
            unsigned char l = (got == 0) ? lo : 0x80;
            unsigned char h = (got == 0) ? hi : 0xBF;
            if (b < l || b > h) { bad = true; break; }
            cp = (cp << 6) | (b & 0x3F);
            ++j; ++got;
        }
        if (bad) { emit_fffd(); i = j; continue; }
        utf8_append(out, cp);
        i = j;
    }
    return out;
}

// ============================================================================
// BLAKE2b (unkeyed, variable digest length 1..64) for cache_salt parity
// ============================================================================
static uint64_t load64_le(const uint8_t* p) {
    uint64_t v = 0;
    for (int i = 7; i >= 0; --i) v = (v << 8) | p[i];
    return v;
}
static void store64_le(uint8_t* p, uint64_t v) {
    for (int i = 0; i < 8; ++i) { p[i] = (uint8_t)(v & 0xFF); v >>= 8; }
}
static inline uint64_t rotr64(uint64_t x, int n) { return (x >> n) | (x << (64 - n)); }

static void blake2b(const void* data, size_t len, uint8_t* out, size_t outlen) {
    static const uint64_t IV[8] = {
        0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL, 0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL,
        0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL, 0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL
    };
    static const uint8_t SIGMA[12][16] = {
        {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15},
        {14,10,4,8,9,15,13,6,1,12,0,2,11,7,5,3},
        {11,8,12,0,5,2,15,13,10,14,3,6,7,1,9,4},
        {7,9,3,1,13,12,11,14,2,6,5,10,4,0,15,8},
        {9,0,5,7,2,4,10,15,14,1,11,12,6,8,3,13},
        {2,12,6,10,0,11,8,3,4,13,7,5,15,14,1,9},
        {12,5,1,15,14,13,4,10,0,7,6,3,9,2,8,11},
        {13,11,7,14,12,1,3,9,5,0,15,4,8,6,2,10},
        {6,15,14,9,11,3,0,8,12,2,13,7,1,4,10,5},
        {10,2,8,4,7,6,1,5,15,11,9,14,3,12,13,0},
        {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15},
        {14,10,4,8,9,15,13,6,1,12,0,2,11,7,5,3}
    };
    uint64_t h[8];
    for (int i = 0; i < 8; ++i) h[i] = IV[i];
    h[0] ^= 0x01010000ULL ^ (uint64_t)outlen;
    uint8_t block[128];
    const uint8_t* in = (const uint8_t*)data;
    size_t pos = 0;
    uint64_t t = 0;
    auto compress = [&](const uint8_t* blk, uint64_t tcount, bool last) {
        uint64_t v[16], m[16];
        for (int i = 0; i < 8; ++i) { v[i] = h[i]; v[i + 8] = IV[i]; }
        v[12] ^= tcount;
        if (last) v[14] = ~v[14];
        for (int i = 0; i < 16; ++i) m[i] = load64_le(blk + i * 8);
        auto G = [&](int a, int b, int c, int d, uint64_t x, uint64_t y) {
            v[a] = v[a] + v[b] + x; v[d] = rotr64(v[d] ^ v[a], 32);
            v[c] = v[c] + v[d]; v[b] = rotr64(v[b] ^ v[c], 24);
            v[a] = v[a] + v[b] + y; v[d] = rotr64(v[d] ^ v[a], 16);
            v[c] = v[c] + v[d]; v[b] = rotr64(v[b] ^ v[c], 63);
        };
        for (int r = 0; r < 12; ++r) {
            const uint8_t* s = SIGMA[r];
            G(0, 4, 8, 12, m[s[0]], m[s[1]]);
            G(1, 5, 9, 13, m[s[2]], m[s[3]]);
            G(2, 6, 10, 14, m[s[4]], m[s[5]]);
            G(3, 7, 11, 15, m[s[6]], m[s[7]]);
            G(0, 5, 10, 15, m[s[8]], m[s[9]]);
            G(1, 6, 11, 12, m[s[10]], m[s[11]]);
            G(2, 7, 8, 13, m[s[12]], m[s[13]]);
            G(3, 4, 9, 14, m[s[14]], m[s[15]]);
        }
        for (int i = 0; i < 8; ++i) h[i] ^= v[i] ^ v[i + 8];
    };
    while (len - pos > 128) {
        std::memcpy(block, in + pos, 128);
        t += 128;
        compress(block, t, false);
        pos += 128;
    }
    size_t rem = len - pos;
    std::memset(block, 0, 128);
    if (rem) std::memcpy(block, in + pos, rem);
    t += rem;
    compress(block, t, true);
    uint8_t full[64];
    for (int i = 0; i < 8; ++i) store64_le(full + i * 8, h[i]);
    std::memcpy(out, full, outlen);
}

// ============================================================================
// Minimal recursive-descent JSON parser (no external dependencies)
// ============================================================================
struct JVal {
    enum Type { NUL = 0, BOOL, NUM, STR, ARR, OBJ, INT_ARR } type = NUL;
    bool b = false;
    double num = 0.0;
    std::string num_raw;
    std::string str;
    std::vector<JVal> arr;
    std::vector<int32_t> int_arr;
    std::vector<std::pair<std::string, JVal>> obj;

    const JVal* find(const char* k) const {
        if (type != OBJ) return nullptr;
        for (const auto& kv : obj) if (kv.first == k) return &kv.second;
        return nullptr;
    }
    bool has(const char* k) const { return find(k) != nullptr; }
    std::string str_or(const char* k, const std::string& def) const {
        const JVal* v = find(k);
        return (v && v->type == STR) ? v->str : def;
    }
    double num_or(const char* k, double def) const {
        const JVal* v = find(k);
        return (v && v->type == NUM) ? v->num : def;
    }
    int64_t int_or(const char* k, int64_t def) const {
        const JVal* v = find(k);
        if (!v || v->type != NUM) return def;
        if (!v->num_raw.empty()) return (int64_t)std::strtoll(v->num_raw.c_str(), nullptr, 10);
        return (int64_t)v->num;
    }
    uint64_t u64_or(const char* k, uint64_t def) const {
        const JVal* v = find(k);
        if (!v || v->type != NUM) return def;
        if (!v->num_raw.empty()) return (uint64_t)std::strtoull(v->num_raw.c_str(), nullptr, 10);
        return (uint64_t)v->num;
    }
    bool bool_or(const char* k, bool def) const {
        const JVal* v = find(k);
        if (!v) return def;
        if (v->type == BOOL) return v->b;
        if (v->type == NUM) return v->num != 0.0;
        return def;
    }
};

class JsonParser {
public:
    JsonParser(const char* data, size_t len) : p_(data), e_(data + len) {}
    bool parse(JVal& out) {
        skip_ws();
        if (!parse_value(out, 0)) return false;
        skip_ws();
        return p_ == e_;
    }
private:
    const char* p_;
    const char* e_;
    void skip_ws() {
        while (p_ < e_) {
            char c = *p_;
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') ++p_;
            else break;
        }
    }
    bool lit(const char* s, size_t n) {
        if ((size_t)(e_ - p_) < n) return false;
        if (std::memcmp(p_, s, n) != 0) return false;
        p_ += n;
        return true;
    }
    static int hex_val(char c) {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    }
    bool parse_hex4(uint32_t& out) {
        if (e_ - p_ < 4) return false;
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            int h = hex_val(p_[i]);
            if (h < 0) return false;
            v = (v << 4) | (uint32_t)h;
        }
        p_ += 4;
        out = v;
        return true;
    }
    bool parse_string(std::string& out) {
        if (p_ >= e_ || *p_ != '"') return false;
        ++p_;
        out.clear();
        while (p_ < e_) {
            const char* run = p_;
#if defined(__aarch64__)
            const uint8x16_t v_quote = vdupq_n_u8((uint8_t)'"');
            const uint8x16_t v_bslash = vdupq_n_u8((uint8_t)'\\');
            const uint8x16_t v_ctrl = vdupq_n_u8(0x20u);
            while ((size_t)(e_ - p_) >= 16) {
                uint8x16_t v = vld1q_u8((const uint8_t*)p_);
                uint8x16_t m = vorrq_u8(vorrq_u8(vceqq_u8(v, v_quote), vceqq_u8(v, v_bslash)),
                                        vcltq_u8(v, v_ctrl));
                if (vmaxvq_u8(m) != 0) break;
                p_ += 16;
            }
#endif
            while (p_ < e_) {
                unsigned char ch = (unsigned char)*p_;
                if (ch == '"' || ch == '\\' || ch < 0x20) break;
                ++p_;
            }
            if (p_ > run) out.append(run, (size_t)(p_ - run));
            if (p_ >= e_) return false;
            unsigned char c = (unsigned char)*p_++;
            if (c == '"') return true;
            if (c == '\\') {
                if (p_ >= e_) return false;
                char esc = *p_++;
                switch (esc) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0;
                        if (!parse_hex4(cp)) return false;
                        if (cp >= 0xD800 && cp <= 0xDBFF) {
                            if (e_ - p_ >= 2 && p_[0] == '\\' && p_[1] == 'u') {
                                const char* save = p_;
                                p_ += 2;
                                uint32_t lo = 0;
                                if (!parse_hex4(lo)) return false;
                                if (lo >= 0xDC00 && lo <= 0xDFFF) {
                                    cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                                } else {
                                    utf8_append(out, cp);
                                    cp = lo;
                                }
                                (void)save;
                            }
                        }
                        utf8_append(out, cp);
                        break;
                    }
                    default: return false;
                }
            } else {
                return false;
            }
        }
        return false;
    }
    bool parse_number(JVal& out) {
        const char* start = p_;
        if (p_ < e_ && *p_ == '-') ++p_;
        while (p_ < e_ && *p_ >= '0' && *p_ <= '9') ++p_;
        if (p_ < e_ && *p_ == '.') {
            ++p_;
            while (p_ < e_ && *p_ >= '0' && *p_ <= '9') ++p_;
        }
        if (p_ < e_ && (*p_ == 'e' || *p_ == 'E')) {
            ++p_;
            if (p_ < e_ && (*p_ == '+' || *p_ == '-')) ++p_;
            while (p_ < e_ && *p_ >= '0' && *p_ <= '9') ++p_;
        }
        if (p_ == start) return false;
        std::string tmp(start, (size_t)(p_ - start));
        char* endp = nullptr;
        out.type = JVal::NUM;
        out.num = std::strtod(tmp.c_str(), &endp);
        out.num_raw = tmp;
        return endp && *endp == '\0';
    }
    // Fast zero-JVal int32 array parser for pre-tokenized "prompt": [id0, id1, ...].
    // Returns 1 on full INT_ARR success, 0 if caller should resume standard ARR parsing at p_
    // (with any already-parsed prefix materialized into out.arr).
    int try_parse_int32_array(JVal& out) {
        out.int_arr.clear();
        const char* p = p_;
        const char* e = e_;
        while (true) {
            while (p < e && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
            const char* elem_start = p;
            if (p >= e) { p_ = elem_start; break; }
            bool neg = false;
            if (*p == '-') { neg = true; ++p; }
            if (p >= e || (unsigned)(*p - '0') >= 10u) { p_ = elem_start; break; }
            int64_t val = 0;
            bool overflow = false;
            while (p < e) {
                unsigned d = (unsigned)(*p - '0');
                if (d >= 10u) break;
                val = val * 10 + (int64_t)d;
                if (val > 2147483648LL) { overflow = true; ++p; break; }
                ++p;
            }
            if (overflow || (p < e && (*p == '.' || *p == 'e' || *p == 'E'))) {
                p_ = elem_start;
                break;
            }
            int64_t sval = neg ? -val : val;
            if (sval < INT32_MIN || sval > INT32_MAX) {
                p_ = elem_start;
                break;
            }
            while (p < e && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
            if (p >= e) { p_ = elem_start; break; }
            if (*p == ',') {
                out.int_arr.push_back((int32_t)sval);
                ++p;
                continue;
            }
            if (*p == ']') {
                out.int_arr.push_back((int32_t)sval);
                p_ = p + 1;
                out.type = JVal::INT_ARR;
                return 1;
            }
            p_ = elem_start;
            break;
        }
        // Fallback: materialize any integer prefix into out.arr and let normal ARR loop finish.
        out.type = JVal::ARR;
        out.arr.clear();
        out.arr.reserve(out.int_arr.size() + 4);
        for (int32_t iv : out.int_arr) {
            JVal elem;
            elem.type = JVal::NUM;
            elem.num = (double)iv;
            append_int32_fast(elem.num_raw, iv);
            out.arr.push_back(std::move(elem));
        }
        std::vector<int32_t>().swap(out.int_arr);
        return 0;
    }
    bool parse_value(JVal& out, int depth, bool allow_int_arr = false) {
        if (depth > 128) return false;
        skip_ws();
        if (p_ >= e_) return false;
        char c = *p_;
        if (c == '{') {
            ++p_;
            out.type = JVal::OBJ;
            out.obj.clear();
            skip_ws();
            if (p_ < e_ && *p_ == '}') { ++p_; return true; }
            while (true) {
                skip_ws();
                std::string key;
                if (!parse_string(key)) return false;
                skip_ws();
                if (p_ >= e_ || *p_ != ':') return false;
                ++p_;
                JVal v;
                bool child_fast_ints = (key == "prompt" || key == "input_ids" || key == "tokens");
                if (!parse_value(v, depth + 1, child_fast_ints)) return false;
                out.obj.emplace_back(std::move(key), std::move(v));
                skip_ws();
                if (p_ >= e_) return false;
                if (*p_ == ',') { ++p_; continue; }
                if (*p_ == '}') { ++p_; return true; }
                return false;
            }
        }
        if (c == '[') {
            ++p_;
            skip_ws();
            if (p_ < e_ && *p_ == ']') {
                ++p_;
                out.type = JVal::ARR;
                out.arr.clear();
                return true;
            }
            if (allow_int_arr && p_ < e_ && ((*p_ >= '0' && *p_ <= '9') || *p_ == '-')) {
                if (try_parse_int32_array(out) == 1) return true;
            } else {
                out.type = JVal::ARR;
                out.arr.clear();
            }
            while (true) {
                JVal v;
                if (!parse_value(v, depth + 1, false)) return false;
                out.arr.push_back(std::move(v));
                skip_ws();
                if (p_ >= e_) return false;
                if (*p_ == ',') { ++p_; continue; }
                if (*p_ == ']') { ++p_; return true; }
                return false;
            }
        }
        if (c == '"') { out.type = JVal::STR; return parse_string(out.str); }
        if (c == 't') { out.type = JVal::BOOL; out.b = true; return lit("true", 4); }
        if (c == 'f') { out.type = JVal::BOOL; out.b = false; return lit("false", 5); }
        if (c == 'n') { out.type = JVal::NUL; return lit("null", 4); }
        return parse_number(out);
    }
};

static bool read_entire_file(const char* path, std::string& out) {
    FILE* f = std::fopen(path, "rb");
    if (!f) return false;
    if (std::fseek(f, 0, SEEK_END) != 0) { std::fclose(f); return false; }
    long sz = std::ftell(f);
    if (sz < 0) { std::fclose(f); return false; }
    std::fseek(f, 0, SEEK_SET);
    out.resize((size_t)sz);
    size_t rd = sz > 0 ? std::fread(&out[0], 1, (size_t)sz, f) : 0;
    std::fclose(f);
    return rd == (size_t)sz;
}

static std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", (int)c);
                    out += buf;
                } else {
                    out.push_back((char)c);
                }
        }
    }
    return out;
}

// Python json.dumps(v, ensure_ascii=False) compatible serializer (default separators ", " / ": ").
static std::string json_dump_py(const JVal& v) {
    switch (v.type) {
        case JVal::NUL: return "null";
        case JVal::BOOL: return v.b ? "true" : "false";
        case JVal::NUM: {
            if (!v.num_raw.empty()) {
                if (v.num_raw.find('.') == std::string::npos &&
                    v.num_raw.find('e') == std::string::npos &&
                    v.num_raw.find('E') == std::string::npos) return v.num_raw;
            }
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%.17g", v.num);
            return std::string(buf);
        }
        case JVal::STR: return "\"" + json_escape(v.str) + "\"";
        case JVal::ARR: {
            std::string out = "[";
            for (size_t i = 0; i < v.arr.size(); ++i) {
                if (i) out += ", ";
                out += json_dump_py(v.arr[i]);
            }
            out += "]";
            return out;
        }
        case JVal::INT_ARR: {
            std::string out;
            out.reserve(v.int_arr.size() * 8 + 4);
            out.push_back('[');
            for (size_t i = 0; i < v.int_arr.size(); ++i) {
                if (i) out += ", ";
                append_int32_fast(out, v.int_arr[i]);
            }
            out.push_back(']');
            return out;
        }
        case JVal::OBJ: {
            std::string out = "{";
            for (size_t i = 0; i < v.obj.size(); ++i) {
                if (i) out += ", ";
                out += "\"" + json_escape(v.obj[i].first) + "\": ";
                out += json_dump_py(v.obj[i].second);
            }
            out += "}";
            return out;
        }
    }
    return "null";
}

// ============================================================================
// Qwen4 Tokenizer (GPT-2 byte-level BPE from tokenizer.json + Qwen4 chat template)
// ============================================================================
struct ChatToolCall {
    std::string id;
    std::string name;
    JVal arguments; // OBJ (possibly empty)
};

struct ChatContentPart {
    enum Kind { TEXT, IMAGE, VIDEO } kind = TEXT;
    std::string text;  // text content for TEXT; media src URI for IMAGE/VIDEO
};

struct ChatMessage {
    std::string role;
    std::string content;
    bool has_reasoning_content = false;
    std::string reasoning_content;
    std::vector<ChatToolCall> tool_calls;
    std::string tool_call_id;
    std::vector<ChatContentPart> parts;  // non-empty only when message contains IMAGE/VIDEO
};

struct ChatTemplateOptions {
    bool has_enable_thinking = false;
    bool enable_thinking = false;
    bool has_reasoning_effort = false;
    std::string reasoning_effort;
    bool preserve_thinking = true;
    bool add_generation_prompt = true;
    const JVal* tools = nullptr; // array of OpenAI tool specs (may be null)
};

// ============================================================================
// Persistent lock-free parallel chunk-dispatch tokenizer worker pool
// ============================================================================
class TokWorkerPool {
public:
    using TaskFn = void (*)(const void* ctx, size_t idx);

    explicit TokWorkerPool(size_t n_workers) : n_workers_(n_workers) {
        workers_.reserve(n_workers_);
        for (size_t w = 0; w < n_workers_; ++w) {
            workers_.emplace_back([this]() { worker_loop(); });
        }
    }
    ~TokWorkerPool() {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            stop_ = true;
        }
        cv_work_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
    }

    size_t concurrency() const { return n_workers_ + 1; }

    void run(size_t n_tasks, TaskFn fn, const void* ctx) {
        if (n_tasks == 0) return;
        if (n_tasks == 1 || n_workers_ == 0) {
            for (size_t i = 0; i < n_tasks; ++i) fn(ctx, i);
            return;
        }
        // try_to_lock avoids oversubscription when B>1 HTTP requests tokenize concurrently.
        std::unique_lock<std::mutex> dlk(dispatch_mtx_, std::try_to_lock);
        if (!dlk.owns_lock()) {
            for (size_t i = 0; i < n_tasks; ++i) fn(ctx, i);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mtx_);
            fn_ = fn;
            ctx_ = ctx;
            n_tasks_ = n_tasks;
            next_idx_.store(0, std::memory_order_relaxed);
            active_workers_ = n_workers_;
            ++epoch_;
        }
        cv_work_.notify_all();
        while (true) {
            size_t idx = next_idx_.fetch_add(1, std::memory_order_relaxed);
            if (idx >= n_tasks) break;
            fn(ctx, idx);
        }
        {
            std::unique_lock<std::mutex> lk(mtx_);
            cv_done_.wait(lk, [this]() { return active_workers_ == 0; });
        }
    }

private:
    void worker_loop() {
        uint64_t seen_epoch = 0;
        while (true) {
            TaskFn fn = nullptr;
            const void* ctx = nullptr;
            size_t n_tasks = 0;
            {
                std::unique_lock<std::mutex> lk(mtx_);
                cv_work_.wait(lk, [&]() { return stop_ || epoch_ != seen_epoch; });
                if (stop_) return;
                seen_epoch = epoch_;
                fn = fn_;
                ctx = ctx_;
                n_tasks = n_tasks_;
            }
            while (true) {
                size_t idx = next_idx_.fetch_add(1, std::memory_order_relaxed);
                if (idx >= n_tasks) break;
                fn(ctx, idx);
            }
            {
                std::lock_guard<std::mutex> lk(mtx_);
                if (--active_workers_ == 0) cv_done_.notify_one();
            }
        }
    }

    size_t n_workers_ = 0;
    std::vector<std::thread> workers_;
    std::mutex dispatch_mtx_;
    std::mutex mtx_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    uint64_t epoch_ = 0;
    size_t active_workers_ = 0;
    bool stop_ = false;
    TaskFn fn_ = nullptr;
    const void* ctx_ = nullptr;
    size_t n_tasks_ = 0;
    std::atomic<size_t> next_idx_{0};
};

static TokWorkerPool& global_tok_pool() {
    static TokWorkerPool pool([]() -> size_t {
        unsigned hc = std::thread::hardware_concurrency();
        if (hc <= 2) return 0;
        // Default 8 background workers (+ caller = 9 threads across 10 pinned Grace cores).
        return std::min<size_t>(8, (size_t)(hc - 1));
    }());
    return pool;
}

static inline uint64_t fast_hash64(const char* p, size_t len) {
    uint64_t h = 0x9E3779B97F4A7C15ULL ^ (len * 0xBF58476D1CE4E5B9ULL);
    while (len >= 8) {
        uint64_t v;
        std::memcpy(&v, p, 8);
        h ^= v;
        h *= 0x94D049BB133111EBULL;
        h ^= h >> 31;
        p += 8;
        len -= 8;
    }
    if (len >= 4) {
        uint32_t v;
        std::memcpy(&v, p, 4);
        h ^= (uint64_t)v;
        h *= 0xBF58476D1CE4E5B9ULL;
        p += 4;
        len -= 4;
    }
    while (len > 0) {
        h ^= (uint64_t)(unsigned char)(*p++);
        h *= 0x100000001B3ULL;
        --len;
    }
    h ^= h >> 30;
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 27;
    h *= 0x94D049BB133111EBULL;
    h ^= h >> 31;
    return h;
}

class Qwen4Tokenizer {
public:
    // Special token ids parsed dynamically from tokenizer.json added_tokens.
    int32_t id_endoftext = 248044;
    int32_t id_im_start = 248045;
    int32_t id_im_end = 248046;
    int32_t id_eos = 248046;
    int32_t id_vision_start = 248053;
    int32_t id_vision_end = 248054;
    int32_t id_image_pad = 248056;
    int32_t id_video_pad = 248057;
    int32_t id_tool_call_start = 248058;
    int32_t id_tool_call_end = 248059;
    int32_t id_tool_response_start = 248066;
    int32_t id_tool_response_end = 248067;
    int32_t id_think_start = 248068;
    int32_t id_think_end = 248069;
    int32_t vocab_size_ = 0;

    bool load(const std::string& tokenizer_path, std::string& err);
    int32_t vocab_size() const { return vocab_size_; }
    const std::string& loaded_path() const { return loaded_path_; }

    std::vector<int32_t> encode_text(const std::string& text, bool allow_special) const;
    std::vector<int32_t> encode_text_legacy(const std::string& text, bool allow_special) const;
    void clear_memo() const;
    std::string decode(const std::vector<int32_t>& ids, bool skip_special) const;
    std::string decode_one_surface(int32_t id) const;

    bool encode_chat(const std::vector<ChatMessage>& messages,
                     const ChatTemplateOptions& opts,
                     std::vector<int32_t>& out_ids,
                     bool& prompt_ends_with_think,
                     std::string& err) const;

private:
    struct TrieChild { unsigned char c; int next; };
    struct TrieNode {
        std::vector<TrieChild> children;
        int32_t token_id = -1;
    };

    // 64-byte single-cacheline lock-free seqlock word memoization record.
    static constexpr size_t kMemoSlots = 131072; // 8.0 MiB shared across all threads & turns
    struct WordMemoPayload {
        uint32_t hash_hi;
        uint8_t  len;
        uint8_t  n_ids;
        char     bytes[26];
        int32_t  ids[6];
    };
    static_assert(sizeof(WordMemoPayload) == 56, "WordMemoPayload must be 56 bytes");

    struct alignas(64) WordMemoSlot {
        std::atomic<uint64_t> seq{0};
        std::atomic<uint64_t> words[7];
        WordMemoSlot() : seq(0) {
            for (int i = 0; i < 7; ++i) words[i].store(0, std::memory_order_relaxed);
        }
    };
    static_assert(sizeof(WordMemoSlot) == 64, "WordMemoSlot must be 64 bytes");

    struct WordMemoTable {
        std::vector<WordMemoSlot> slots;
        WordMemoTable() : slots(kMemoSlots) {}
        void clear() {
            for (auto& s : slots) {
                s.seq.store(0, std::memory_order_relaxed);
                for (int i = 0; i < 7; ++i) s.words[i].store(0, std::memory_order_relaxed);
            }
        }
    };

    struct RawVocabSlot {
        uint64_t hash = 0;
        uint32_t offset = 0;
        uint32_t len = 0;
        int32_t  id = -1;
        int32_t  pad = 0;
    };

    struct PairMergeSlot {
        uint64_t key = ~0ULL;
        int32_t  id = -1;
        int32_t  pad = 0;
    };

    struct WorkChunk {
        const char* ptr = nullptr;
        size_t len = 0;
        bool allow_special = false;
    };

    std::unordered_map<std::string, int32_t> vocab_;      // model.vocab surface -> id (BPE only)
    std::unordered_map<std::string, int32_t> content_ids_; // added token content -> id
    std::vector<std::string> id_to_token_;
    std::vector<uint8_t> skip_special_;
    std::unordered_map<uint32_t, uint8_t> cp_to_byte_;
    std::string byte_to_surf_[256];
    int32_t byte_to_id_[256];
    std::vector<TrieNode> trie_;
    int32_t max_vocab_id_ = -1;
    std::string loaded_path_;

    // Fast BPE & special-token acceleration tables
    bool all_bytes_mapped_ = false;
    bool special_first_byte_[256]{};
    bool only_lt_special_ = false;
    bool no_special_has_newline_ = true;
    std::vector<char> raw_arena_;
    std::vector<RawVocabSlot> raw_vocab_;
    size_t raw_vocab_mask_ = 0;
    std::vector<PairMergeSlot> pair_table_;
    size_t pair_table_mask_ = 0;
    std::shared_ptr<WordMemoTable> memo_;

    static uint64_t pair_key(int32_t a, int32_t b) {
        return ((uint64_t)(uint32_t)a << 32) | (uint32_t)b;
    }
    void build_byte_tables();
    void build_fast_bpe_tables();
    int32_t find_raw_vocab(const char* p, size_t len, uint64_t h) const;
    int32_t find_pair_merge(int32_t a, int32_t b) const;
    bool memo_lookup(uint64_t h, const char* p, size_t len, std::vector<int32_t>& out) const;
    void memo_insert(uint64_t h, const char* p, size_t len, const int32_t* ids, size_t n_ids) const;
    void encode_piece_fast(const char* p, size_t len, std::vector<int32_t>& out) const;
    void encode_normal_span_serial(const char* s, size_t n, std::vector<int32_t>& out) const;
    void tokenize_span_serial(const char* s, size_t n, bool allow_special, std::vector<int32_t>& out) const;
    void encode_chunks_parallel(const std::vector<WorkChunk>& chunks, std::vector<int32_t>& out) const;
    void append_work_chunks(const char* s, size_t n, bool allow_special, size_t target_bytes,
                            std::vector<WorkChunk>& chunks) const;

    void add_special_token(const std::string& s, int32_t id);
    int32_t match_special(const std::string& text, size_t pos, size_t& matched_len) const;
    int32_t match_special_ptr(const char* text, size_t n, size_t pos, size_t& matched_len) const;
    void encode_normal_legacy(const std::string& text, std::vector<int32_t>& out) const;
    std::vector<int32_t> bpe_piece(const std::string& piece) const;
    static size_t match_piece_ptr(const char* s, size_t n, size_t i);
    static size_t match_piece(const std::string& s, size_t i);
    static void split_regex(const std::string& s, std::vector<std::string>& pieces);
    void tokenize_segment(const std::string& text, bool allow_special, std::vector<int32_t>& out) const;
};

static bool resolve_tokenizer_path(const std::string& in, std::string& out) {
    struct stat st;
    if (stat(in.c_str(), &st) == 0) {
        if (S_ISDIR(st.st_mode)) {
            std::string p1 = in + "/tokenizer.json";
            if (stat(p1.c_str(), &st) == 0 && S_ISREG(st.st_mode)) { out = p1; return true; }
            std::string p2 = in + "/tokenizer-compat/tokenizer.json";
            if (stat(p2.c_str(), &st) == 0 && S_ISREG(st.st_mode)) { out = p2; return true; }
            return false;
        }
        out = in;
        return true;
    }
    // Convenience: given ".../tokenizer.json" that is missing, fall back to tokenizer-compat sibling.
    const std::string suffix = "/tokenizer.json";
    if (in.size() > suffix.size() && in.compare(in.size() - suffix.size(), suffix.size(), suffix) == 0) {
        std::string base = in.substr(0, in.size() - suffix.size());
        std::string p2 = base + "/tokenizer-compat/tokenizer.json";
        if (stat(p2.c_str(), &st) == 0 && S_ISREG(st.st_mode)) { out = p2; return true; }
    }
    return false;
}

void Qwen4Tokenizer::build_byte_tables() {
    std::vector<int> bs;
    for (int b = 33; b <= 126; ++b) bs.push_back(b);
    for (int b = 161; b <= 172; ++b) bs.push_back(b);
    for (int b = 174; b <= 255; ++b) bs.push_back(b);
    std::vector<int> cs = bs;
    int n = 0;
    std::vector<bool> in_bs(256, false);
    for (int b : bs) in_bs[b] = true;
    for (int b = 0; b < 256; ++b) {
        if (!in_bs[b]) { bs.push_back(b); cs.push_back(256 + n); ++n; }
    }
    cp_to_byte_.clear();
    for (size_t i = 0; i < bs.size(); ++i) cp_to_byte_[(uint32_t)cs[i]] = (uint8_t)bs[i];
    for (int b = 0; b < 256; ++b) {
        byte_to_surf_[b].clear();
        // find cp mapped to byte b
        for (const auto& kv : cp_to_byte_) {
            if (kv.second == (uint8_t)b) { utf8_append(byte_to_surf_[b], kv.first); break; }
        }
        auto it = vocab_.find(byte_to_surf_[b]);
        byte_to_id_[b] = (it != vocab_.end()) ? it->second : -1;
    }
}

void Qwen4Tokenizer::add_special_token(const std::string& s, int32_t id) {
    if (s.empty()) return;
    int node = 0;
    for (unsigned char c : s) {
        int nxt = -1;
        for (const auto& ch : trie_[node].children) {
            if (ch.c == c) { nxt = ch.next; break; }
        }
        if (nxt < 0) {
            nxt = (int)trie_.size();
            trie_.push_back(TrieNode{});
            trie_[node].children.push_back(TrieChild{c, nxt});
        }
        node = nxt;
    }
    trie_[node].token_id = id;
}

int32_t Qwen4Tokenizer::match_special_ptr(const char* text, size_t n, size_t pos, size_t& matched_len) const {
    int node = 0;
    int32_t best = -1;
    size_t best_len = 0;
    size_t j = pos;
    while (j < n) {
        unsigned char c = (unsigned char)text[j];
        int nxt = -1;
        for (const auto& ch : trie_[node].children) {
            if (ch.c == c) { nxt = ch.next; break; }
        }
        if (nxt < 0) break;
        node = nxt;
        ++j;
        if (trie_[node].token_id >= 0) {
            best = trie_[node].token_id;
            best_len = j - pos;
        }
    }
    if (best >= 0) matched_len = best_len;
    return best;
}

int32_t Qwen4Tokenizer::match_special(const std::string& text, size_t pos, size_t& matched_len) const {
    return match_special_ptr(text.data(), text.size(), pos, matched_len);
}

void Qwen4Tokenizer::clear_memo() const {
    if (memo_) memo_->clear();
}

int32_t Qwen4Tokenizer::find_raw_vocab(const char* p, size_t len, uint64_t h) const {
    if (raw_vocab_.empty() || len == 0) return -1;
    size_t idx = (size_t)h & raw_vocab_mask_;
    while (true) {
        const RawVocabSlot& sl = raw_vocab_[idx];
        if (sl.id < 0) return -1;
        if (sl.hash == h && sl.len == len &&
            std::memcmp(raw_arena_.data() + sl.offset, p, len) == 0) {
            return sl.id;
        }
        idx = (idx + 1) & raw_vocab_mask_;
    }
}

int32_t Qwen4Tokenizer::find_pair_merge(int32_t a, int32_t b) const {
    if (pair_table_.empty()) return -1;
    uint64_t key = pair_key(a, b);
    uint64_t h = key * 0x9E3779B97F4A7C15ULL;
    h ^= h >> 31;
    size_t idx = (size_t)h & pair_table_mask_;
    while (true) {
        const PairMergeSlot& sl = pair_table_[idx];
        if (sl.key == key) return sl.id;
        if (sl.key == ~0ULL) return -1;
        idx = (idx + 1) & pair_table_mask_;
    }
}

void Qwen4Tokenizer::build_fast_bpe_tables() {
    std::memset(special_first_byte_, 0, sizeof(special_first_byte_));
    if (!trie_.empty()) {
        for (const auto& ch : trie_[0].children) special_first_byte_[ch.c] = true;
        only_lt_special_ = (trie_[0].children.size() == 1 && trie_[0].children[0].c == '<');
    } else {
        only_lt_special_ = false;
    }
    no_special_has_newline_ = true;
    for (const auto& kv : content_ids_) {
        if (kv.first.find('\n') != std::string::npos || kv.first.find('\r') != std::string::npos) {
            no_special_has_newline_ = false;
            break;
        }
    }

    all_bytes_mapped_ = true;
    for (int b = 0; b < 256; ++b) {
        if (byte_to_id_[b] < 0) { all_bytes_mapped_ = false; break; }
    }

    raw_arena_.clear();
    raw_vocab_.clear();
    raw_vocab_mask_ = 0;
    pair_table_.clear();
    pair_table_mask_ = 0;
    memo_ = std::make_shared<WordMemoTable>();

    if (!all_bytes_mapped_ || vocab_.empty()) return;

    struct DecodedEntry {
        uint32_t offset;
        uint32_t len;
        int32_t  id;
        uint64_t hash;
    };
    std::vector<DecodedEntry> entries;
    entries.reserve(vocab_.size());
    raw_arena_.reserve(vocab_.size() * 6);

    std::string raw_tmp;
    std::string check_surf;
    for (const auto& kv : vocab_) {
        const std::string& surf = kv.first;
        int32_t id = kv.second;
        if (surf.empty() || id < 0) continue;
        raw_tmp.clear();
        bool ok = true;
        size_t i = 0;
        while (i < surf.size()) {
            uint32_t cp = 0;
            size_t l = utf8_decode_ptr(surf.data(), surf.size(), i, cp);
            auto it = cp_to_byte_.find(cp);
            if (it == cp_to_byte_.end()) { ok = false; break; }
            raw_tmp.push_back((char)it->second);
            i += l;
        }
        if (!ok || raw_tmp.empty()) continue;
        check_surf.clear();
        for (unsigned char b : raw_tmp) check_surf += byte_to_surf_[b];
        if (check_surf != surf) continue;

        uint32_t off = (uint32_t)raw_arena_.size();
        uint32_t rlen = (uint32_t)raw_tmp.size();
        raw_arena_.insert(raw_arena_.end(), raw_tmp.data(), raw_tmp.data() + rlen);
        uint64_t h = fast_hash64(raw_tmp.data(), rlen);
        entries.push_back(DecodedEntry{off, rlen, id, h});
    }

    size_t rv_cap = 1024;
    while (rv_cap < entries.size() * 2 + 64) rv_cap <<= 1;
    raw_vocab_.assign(rv_cap, RawVocabSlot{});
    raw_vocab_mask_ = rv_cap - 1;
    for (const auto& e : entries) {
        size_t idx = (size_t)e.hash & raw_vocab_mask_;
        while (raw_vocab_[idx].id >= 0) idx = (idx + 1) & raw_vocab_mask_;
        raw_vocab_[idx] = RawVocabSlot{e.hash, e.offset, e.len, e.id, 0};
    }

    std::vector<PairMergeSlot> pairs;
    pairs.reserve(entries.size() * 3);
    for (const auto& e : entries) {
        if (e.len < 2) continue;
        const char* base = raw_arena_.data() + e.offset;
        for (uint32_t sp = 1; sp < e.len; ++sp) {
            uint64_t h1 = fast_hash64(base, sp);
            int32_t id_a = find_raw_vocab(base, sp, h1);
            if (id_a < 0) continue;
            uint64_t h2 = fast_hash64(base + sp, e.len - sp);
            int32_t id_b = find_raw_vocab(base + sp, e.len - sp, h2);
            if (id_b < 0) continue;
            pairs.push_back(PairMergeSlot{pair_key(id_a, id_b), e.id, 0});
        }
    }

    size_t pt_cap = 1024;
    while (pt_cap < pairs.size() * 2 + 64) pt_cap <<= 1;
    pair_table_.assign(pt_cap, PairMergeSlot{});
    pair_table_mask_ = pt_cap - 1;
    for (const auto& pm : pairs) {
        uint64_t h = pm.key * 0x9E3779B97F4A7C15ULL;
        h ^= h >> 31;
        size_t idx = (size_t)h & pair_table_mask_;
        while (pair_table_[idx].key != ~0ULL && pair_table_[idx].key != pm.key) {
            idx = (idx + 1) & pair_table_mask_;
        }
        pair_table_[idx] = pm;
    }
}

bool Qwen4Tokenizer::load(const std::string& tokenizer_path, std::string& err) {
    std::string actual;
    if (!resolve_tokenizer_path(tokenizer_path, actual)) {
        err = "tokenizer path not found or has no tokenizer.json: " + tokenizer_path;
        return false;
    }
    std::string content;
    if (!read_entire_file(actual.c_str(), content)) {
        err = "failed to read " + actual;
        return false;
    }
    JVal root;
    JsonParser parser(content.data(), content.size());
    if (!parser.parse(root) || root.type != JVal::OBJ) {
        err = "JSON parse failed for " + actual;
        return false;
    }
    const JVal* model = root.find("model");
    if (!model || model->type != JVal::OBJ) { err = "tokenizer.json missing model"; return false; }
    const JVal* vocab_j = model->find("vocab");
    if (!vocab_j || vocab_j->type != JVal::OBJ) { err = "tokenizer.json missing model.vocab"; return false; }

    vocab_.clear();
    content_ids_.clear();
    id_to_token_.clear();
    trie_.clear();
    trie_.push_back(TrieNode{});
    max_vocab_id_ = -1;

    auto ensure_id = [&](int32_t id) {
        if (id > max_vocab_id_) max_vocab_id_ = id;
        if ((int32_t)id_to_token_.size() <= id) id_to_token_.resize((size_t)id + 1);
    };

    for (const auto& kv : vocab_j->obj) {
        if (kv.second.type != JVal::NUM) continue;
        int32_t id = (int32_t)kv.second.num;
        vocab_[kv.first] = id;
        ensure_id(id);
        id_to_token_[(size_t)id] = kv.first;
    }

    const JVal* added_j = root.find("added_tokens");
    if (added_j && added_j->type == JVal::ARR) {
        for (const auto& tv : added_j->arr) {
            if (tv.type != JVal::OBJ) continue;
            const JVal* id_j = tv.find("id");
            const JVal* content_j = tv.find("content");
            if (!id_j || id_j->type != JVal::NUM || !content_j || content_j->type != JVal::STR) continue;
            int32_t id = (int32_t)id_j->num;
            const std::string& content_s = content_j->str;
            content_ids_[content_s] = id;
            ensure_id(id);
            id_to_token_[(size_t)id] = content_s;
            add_special_token(content_s, id);
        }
    }

    // Qwen4 native tokenizer reserves ids up to 248319 (248044 base + 276 specials).
    if (max_vocab_id_ >= 248000 && max_vocab_id_ < 248319) {
        for (int32_t id = max_vocab_id_ + 1; id <= 248319; ++id) {
            std::string name = "<|reserved_token_" + std::to_string(id) + "|>";
            content_ids_[name] = id;
            ensure_id(id);
            id_to_token_[(size_t)id] = name;
            add_special_token(name, id);
        }
    }
    if (id_to_token_.empty() || max_vocab_id_ < 0) { err = "empty vocabulary"; return false; }
    vocab_size_ = max_vocab_id_ + 1;

    build_byte_tables();

    auto id_for = [&](const char* s, int32_t fallback) -> int32_t {
        auto it = content_ids_.find(s);
        return it != content_ids_.end() ? it->second : fallback;
    };
    id_endoftext = id_for("<|endoftext|>", 248044);
    id_im_start = id_for("<|im_start|>", 248045);
    id_im_end = id_for("<|im_end|>", 248046);
    id_eos = id_im_end >= 0 ? id_im_end : id_endoftext;
    id_vision_start = id_for("<|vision_start|>", 248053);
    id_vision_end = id_for("<|vision_end|>", 248054);
    id_image_pad = id_for("<|image_pad|>", 248056);
    id_video_pad = id_for("<|video_pad|>", 248057);
    id_tool_call_start = id_for("<tool_call>", 248058);
    id_tool_call_end = id_for("</tool_call>", 248059);
    id_tool_response_start = id_for("<tool_response>", 248066);
    id_tool_response_end = id_for("</tool_response>", 248067);
    id_think_start = id_for("<think>", 248068);
    id_think_end = id_for("</think>", 248069);

    // Native Qwen4Tokenizer.all_special_ids (HF skip_special_tokens filtering):
    // eos/pad + extra_special_tokens (vision/audio placeholders). <think>/<tool_call>
    // etc. are NOT skipped by HF decode(skip_special_tokens=True).
    skip_special_.assign((size_t)max_vocab_id_ + 1, 0);
    static const char* kSkipNames[] = {
        "<|im_end|>", "<|endoftext|>",
        "<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>",
        "<|audio_start|>", "<|audio_end|>", "<|audio_pad|>"
    };
    for (const char* nm : kSkipNames) {
        auto it = content_ids_.find(nm);
        if (it != content_ids_.end() && it->second >= 0 && (size_t)it->second < skip_special_.size()) {
            skip_special_[(size_t)it->second] = 1;
        }
    }
    build_fast_bpe_tables();
    loaded_path_ = actual;
    return true;
}

size_t Qwen4Tokenizer::match_piece_ptr(const char* s, size_t n, size_t i) {
    if (i >= n) return 0;
    uint32_t cp = 0;
    size_t len = utf8_decode_ptr(s, n, i, cp);

    auto is_ascii_punct = [](unsigned char b) -> bool {
        return !(b == ' ' || (b >= 9 && b <= 13)) && !uni::is_ascii_alpha(b) && !(b >= '0' && b <= '9');
    };

    // Alt 1: (?i:'s|'t|'re|'ve|'m|'ll|'d)
    if (cp == '\'') {
        if (i + 1 < n) {
            char c1 = s[i + 1];
            if (c1 == 's' || c1 == 'S' || c1 == 't' || c1 == 'T' ||
                c1 == 'm' || c1 == 'M' || c1 == 'd' || c1 == 'D') {
                return 2;
            }
            if ((c1 == 'r' || c1 == 'R' || c1 == 'v' || c1 == 'V' || c1 == 'l' || c1 == 'L') &&
                i + 2 < n) {
                char c2 = s[i + 2];
                if ((c1 == 'r' || c1 == 'R') && (c2 == 'e' || c2 == 'E')) return 3;
                if ((c1 == 'v' || c1 == 'V') && (c2 == 'e' || c2 == 'E')) return 3;
                if ((c1 == 'l' || c1 == 'L') && (c2 == 'l' || c2 == 'L')) return 3;
            }
        }
    }

    // Alt 2: [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
    if (uni::is_L(cp) || uni::is_M(cp)) {
        size_t j = i + len;
        while (j < n) {
            unsigned char bj = (unsigned char)s[j];
            if (bj < 0x80) {
                if (!uni::is_ascii_alpha(bj)) break;
                ++j;
                continue;
            }
            uint32_t c2 = 0;
            size_t l2 = utf8_decode_ptr(s, n, j, c2);
            if (!(uni::is_L(c2) || uni::is_M(c2))) break;
            j += l2;
        }
        return j - i;
    }
    if (!(cp == '\r' || cp == '\n' || uni::is_N(cp))) {
        if (i + len < n) {
            uint32_t c2 = 0;
            size_t l2 = utf8_decode_ptr(s, n, i + len, c2);
            if (uni::is_L(c2) || uni::is_M(c2)) {
                size_t j = i + len + l2;
                while (j < n) {
                    unsigned char bj = (unsigned char)s[j];
                    if (bj < 0x80) {
                        if (!uni::is_ascii_alpha(bj)) break;
                        ++j;
                        continue;
                    }
                    uint32_t c3 = 0;
                    size_t l3 = utf8_decode_ptr(s, n, j, c3);
                    if (!(uni::is_L(c3) || uni::is_M(c3))) break;
                    j += l3;
                }
                return j - i;
            }
        }
    }

    // Alt 3: \p{N}
    if (uni::is_N(cp)) return len;

    // Alt 4:  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
    {
        size_t p = i;
        bool start_ok = false;
        if (cp == ' ' && i + 1 < n) {
            unsigned char b1 = (unsigned char)s[i + 1];
            if (b1 < 0x80) {
                if (is_ascii_punct(b1)) { p = i + 1; start_ok = true; }
            } else {
                uint32_t c2 = 0;
                utf8_decode_ptr(s, n, i + 1, c2);
                if (!uni::is_space(c2) && !uni::is_L(c2) && !uni::is_M(c2) && !uni::is_N(c2)) {
                    p = i + 1;
                    start_ok = true;
                }
            }
        } else if (cp != ' ') {
            if (cp < 0x80) {
                if (is_ascii_punct((unsigned char)cp)) { p = i; start_ok = true; }
            } else if (!uni::is_space(cp) && !uni::is_L(cp) && !uni::is_M(cp) && !uni::is_N(cp)) {
                p = i;
                start_ok = true;
            }
        }
        if (start_ok) {
            size_t j = p;
            size_t cnt = 0;
            while (j < n) {
                unsigned char bj = (unsigned char)s[j];
                if (bj < 0x80) {
                    if (!is_ascii_punct(bj)) break;
                    ++j;
                    ++cnt;
                    continue;
                }
                uint32_t c2 = 0;
                size_t l2 = utf8_decode_ptr(s, n, j, c2);
                if (uni::is_space(c2) || uni::is_L(c2) || uni::is_M(c2) || uni::is_N(c2)) break;
                j += l2;
                ++cnt;
            }
            if (cnt > 0) {
                while (j < n && (s[j] == '\r' || s[j] == '\n')) ++j;
                return j - i;
            }
        }
    }

    // Alt 5..7: whitespace handling (\s*[\r\n]+ | \s+(?!\S) | \s+)
    if (uni::is_space(cp)) {
        size_t j = i;
        size_t last_crlf = (size_t)-1;
        size_t last_cp_start = i;
        while (j < n) {
            unsigned char bj = (unsigned char)s[j];
            if (bj < 0x80) {
                if (!(bj == ' ' || (bj >= 9 && bj <= 13))) break;
                if (bj == '\r' || bj == '\n') last_crlf = j;
                last_cp_start = j;
                ++j;
                continue;
            }
            uint32_t c2 = 0;
            size_t l2 = utf8_decode_ptr(s, n, j, c2);
            if (!uni::is_space(c2)) break;
            if (c2 == '\r' || c2 == '\n') last_crlf = j;
            last_cp_start = j;
            j += l2;
        }
        // Alt 5: \s*[\r\n]+
        if (last_crlf != (size_t)-1) {
            size_t e = last_crlf;
            while (e < n && (s[e] == '\r' || s[e] == '\n')) ++e;
            return e - i;
        }
        // Alt 6: \s+(?!\S)
        if (j >= n) return j - i;
        if (last_cp_start > i) return last_cp_start - i;
        // Alt 7: \s+
        if (j > i) return j - i;
    }
    return 0;
}

size_t Qwen4Tokenizer::match_piece(const std::string& s, size_t i) {
    return match_piece_ptr(s.data(), s.size(), i);
}

void Qwen4Tokenizer::split_regex(const std::string& s, std::vector<std::string>& pieces) {
    pieces.clear();
    size_t i = 0, gap_start = 0;
    bool in_gap = false;
    while (i < s.size()) {
        size_t ml = match_piece(s, i);
        if (ml > 0) {
            if (in_gap) {
                if (i > gap_start) pieces.push_back(s.substr(gap_start, i - gap_start));
                in_gap = false;
            }
            pieces.push_back(s.substr(i, ml));
            i += ml;
        } else {
            if (!in_gap) { gap_start = i; in_gap = true; }
            uint32_t cp = 0;
            i += utf8_decode_at(s, i, cp);
        }
    }
    if (in_gap && gap_start < s.size()) pieces.push_back(s.substr(gap_start));
}

std::vector<int32_t> Qwen4Tokenizer::bpe_piece(const std::string& piece) const {
    std::vector<int32_t> out;
    if (piece.empty()) return out;
    // Build surface string (byte-level unicode) for whole piece.
    std::string full;
    full.reserve(piece.size() * 2);
    for (unsigned char b : piece) full += byte_to_surf_[b];
    auto whole = vocab_.find(full);
    if (whole != vocab_.end()) {
        out.push_back(whole->second);
        return out;
    }
    std::vector<std::string> parts;
    parts.reserve(piece.size());
    for (unsigned char b : piece) parts.push_back(byte_to_surf_[b]);
    while (parts.size() >= 2) {
        int32_t best_rank = -1;
        size_t best_i = 0;
        int32_t best_id = -1;
        for (size_t i = 0; i + 1 < parts.size(); ++i) {
            std::string cand = parts[i] + parts[i + 1];
            auto it = vocab_.find(cand);
            if (it != vocab_.end()) {
                int32_t rank = it->second;
                if (best_rank < 0 || rank < best_rank) {
                    best_rank = rank;
                    best_i = i;
                    best_id = it->second;
                }
            }
        }
        (void)best_id;
        if (best_rank < 0) break;
        parts[best_i] = parts[best_i] + parts[best_i + 1];
        parts.erase(parts.begin() + (ptrdiff_t)best_i + 1);
    }
    for (const auto& p : parts) {
        auto it = vocab_.find(p);
        if (it != vocab_.end()) out.push_back(it->second);
    }
    return out;
}

void Qwen4Tokenizer::encode_normal_legacy(const std::string& text, std::vector<int32_t>& out) const {
    if (text.empty()) return;
    struct PieceCacheEntry {
        const Qwen4Tokenizer* owner = nullptr;
        std::string piece;
        std::vector<int32_t> ids;
    };
    static thread_local PieceCacheEntry tl_cache[4096];

    std::vector<std::string> pieces;
    split_regex(text, pieces);
    out.reserve(out.size() + pieces.size());
    for (const auto& piece : pieces) {
        if (piece.empty()) continue;
        if (piece.size() <= 64) {
            uint64_t h = 14695981039346656037ULL;
            for (unsigned char c : piece) { h ^= c; h *= 1099511628211ULL; }
            auto& slot = tl_cache[h & 4095ULL];
            if (slot.owner == this && slot.piece == piece) {
                out.insert(out.end(), slot.ids.begin(), slot.ids.end());
                continue;
            }
            slot.owner = this;
            slot.piece = piece;
            slot.ids = bpe_piece(piece);
            out.insert(out.end(), slot.ids.begin(), slot.ids.end());
        } else {
            auto ids = bpe_piece(piece);
            out.insert(out.end(), ids.begin(), ids.end());
        }
    }
}

std::vector<int32_t> Qwen4Tokenizer::encode_text_legacy(const std::string& text, bool allow_special) const {
    std::vector<int32_t> out;
    if (text.empty()) return out;
    if (!allow_special) {
        encode_normal_legacy(text, out);
        return out;
    }
    std::string buf;
    size_t i = 0;
    while (i < text.size()) {
        size_t mlen = 0;
        int32_t tid = match_special(text, i, mlen);
        if (tid >= 0) {
            if (!buf.empty()) { encode_normal_legacy(buf, out); buf.clear(); }
            out.push_back(tid);
            i += mlen;
        } else {
            buf.push_back(text[i]);
            ++i;
        }
    }
    if (!buf.empty()) encode_normal_legacy(buf, out);
    return out;
}

bool Qwen4Tokenizer::memo_lookup(uint64_t h, const char* p, size_t len, std::vector<int32_t>& out) const {
    if (!memo_ || len < 2 || len > 26) return false;
    const WordMemoSlot& slot = memo_->slots[(size_t)h & (kMemoSlots - 1)];
    uint64_t s1 = slot.seq.load(std::memory_order_acquire);
    if (s1 == 0 || (s1 & 1ULL)) return false;

    uint64_t raw_w[7];
    raw_w[0] = slot.words[0].load(std::memory_order_relaxed);
    WordMemoPayload pay;
    std::memcpy(&pay, raw_w, 8);
    if (pay.hash_hi != (uint32_t)(h >> 32) || pay.len != (uint8_t)len ||
        pay.n_ids == 0 || pay.n_ids > 6) {
        return false;
    }
    for (int k = 1; k < 7; ++k) raw_w[k] = slot.words[k].load(std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_acquire);
    uint64_t s2 = slot.seq.load(std::memory_order_relaxed);
    if (s1 != s2) return false;

    std::memcpy(&pay, raw_w, sizeof(pay));
    if (std::memcmp(pay.bytes, p, len) != 0) return false;
    for (uint8_t k = 0; k < pay.n_ids; ++k) out.push_back(pay.ids[k]);
    return true;
}

void Qwen4Tokenizer::memo_insert(uint64_t h, const char* p, size_t len,
                                 const int32_t* ids, size_t n_ids) const {
    if (!memo_ || len < 2 || len > 26 || n_ids == 0 || n_ids > 6) return;
    WordMemoSlot& slot = memo_->slots[(size_t)h & (kMemoSlots - 1)];
    uint64_t s1 = slot.seq.load(std::memory_order_relaxed);
    if (s1 & 1ULL) return;
    if (!slot.seq.compare_exchange_weak(s1, s1 + 1ULL,
                                        std::memory_order_acq_rel,
                                        std::memory_order_relaxed)) {
        return;
    }
    WordMemoPayload pay{};
    pay.hash_hi = (uint32_t)(h >> 32);
    pay.len = (uint8_t)len;
    pay.n_ids = (uint8_t)n_ids;
    std::memcpy(pay.bytes, p, len);
    for (size_t k = 0; k < n_ids; ++k) pay.ids[k] = ids[k];

    uint64_t raw_w[7];
    std::memcpy(raw_w, &pay, sizeof(pay));
    for (int k = 0; k < 7; ++k) slot.words[k].store(raw_w[k], std::memory_order_relaxed);
    slot.seq.store(s1 + 2ULL, std::memory_order_release);
}

void Qwen4Tokenizer::encode_piece_fast(const char* p, size_t len, std::vector<int32_t>& out) const {
    if (len == 0) return;
    if (!all_bytes_mapped_) {
        auto ids = bpe_piece(std::string(p, len));
        out.insert(out.end(), ids.begin(), ids.end());
        return;
    }
    if (len == 1) {
        out.push_back(byte_to_id_[(unsigned char)p[0]]);
        return;
    }
    uint64_t h = fast_hash64(p, len);
    if (len <= 26 && memo_lookup(h, p, len, out)) return;

    int32_t whole = find_raw_vocab(p, len, h);
    if (whole >= 0) {
        out.push_back(whole);
        if (len <= 26) memo_insert(h, p, len, &whole, 1);
        return;
    }

    int32_t stack_ids[128];
    int32_t stack_ranks[128];
    std::vector<int32_t> heap_ids;
    std::vector<int32_t> heap_ranks;
    int32_t* ids = stack_ids;
    int32_t* ranks = stack_ranks;
    if (len > 128) {
        heap_ids.resize(len);
        heap_ranks.resize(len);
        ids = heap_ids.data();
        ranks = heap_ranks.data();
    }
    for (size_t k = 0; k < len; ++k) ids[k] = byte_to_id_[(unsigned char)p[k]];
    size_t m = len;
    for (size_t i = 0; i + 1 < m; ++i) ranks[i] = find_pair_merge(ids[i], ids[i + 1]);

    while (m >= 2) {
        int32_t best_rank = -1;
        size_t best_i = 0;
        for (size_t i = 0; i + 1 < m; ++i) {
            int32_t r = ranks[i];
            if (r >= 0 && (best_rank < 0 || r < best_rank)) {
                best_rank = r;
                best_i = i;
            }
        }
        if (best_rank < 0) break;
        ids[best_i] = best_rank;
        for (size_t i = best_i + 1; i + 1 < m; ++i) {
            ids[i] = ids[i + 1];
        }
        for (size_t i = best_i + 1; i + 2 < m; ++i) {
            ranks[i] = ranks[i + 1];
        }
        --m;
        if (best_i > 0) ranks[best_i - 1] = find_pair_merge(ids[best_i - 1], ids[best_i]);
        if (best_i + 1 < m) ranks[best_i] = find_pair_merge(ids[best_i], ids[best_i + 1]);
    }

    for (size_t k = 0; k < m; ++k) out.push_back(ids[k]);
    if (len <= 26 && m <= 6) memo_insert(h, p, len, ids, m);
}

void Qwen4Tokenizer::encode_normal_span_serial(const char* s, size_t n, std::vector<int32_t>& out) const {
    if (n == 0) return;
    size_t i = 0, gap_start = 0;
    bool in_gap = false;
    while (i < n) {
        size_t ml = match_piece_ptr(s, n, i);
        if (ml > 0) {
            if (in_gap) {
                if (i > gap_start) encode_piece_fast(s + gap_start, i - gap_start, out);
                in_gap = false;
            }
            encode_piece_fast(s + i, ml, out);
            i += ml;
        } else {
            if (!in_gap) { gap_start = i; in_gap = true; }
            uint32_t cp = 0;
            i += utf8_decode_ptr(s, n, i, cp);
        }
    }
    if (in_gap && gap_start < n) encode_piece_fast(s + gap_start, n - gap_start, out);
}

void Qwen4Tokenizer::tokenize_span_serial(const char* s, size_t n, bool allow_special,
                                          std::vector<int32_t>& out) const {
    if (n == 0) return;
    if (!allow_special || trie_.empty() || trie_[0].children.empty()) {
        encode_normal_span_serial(s, n, out);
        return;
    }
    size_t run_start = 0;
    size_t i = 0;
    while (i < n) {
        if (only_lt_special_) {
#if defined(__aarch64__)
            const uint8x16_t v_lt = vdupq_n_u8((uint8_t)'<');
            while (i + 16 <= n) {
                uint8x16_t v = vld1q_u8((const uint8_t*)(s + i));
                if (vmaxvq_u8(vceqq_u8(v, v_lt)) != 0) break;
                i += 16;
            }
#endif
            while (i < n && s[i] != '<') ++i;
            if (i >= n) break;
        } else {
            while (i < n && !special_first_byte_[(unsigned char)s[i]]) ++i;
            if (i >= n) break;
        }
        size_t mlen = 0;
        int32_t tid = match_special_ptr(s, n, i, mlen);
        if (tid >= 0) {
            if (i > run_start) encode_normal_span_serial(s + run_start, i - run_start, out);
            out.push_back(tid);
            i += mlen;
            run_start = i;
        } else {
            ++i;
        }
    }
    if (run_start < n) encode_normal_span_serial(s + run_start, n - run_start, out);
}

void Qwen4Tokenizer::append_work_chunks(const char* s, size_t n, bool allow_special,
                                        size_t target_bytes, std::vector<WorkChunk>& chunks) const {
    if (n == 0) return;
    if (n <= target_bytes || (allow_special && !no_special_has_newline_)) {
        chunks.push_back(WorkChunk{s, n, allow_special});
        return;
    }
    size_t pos = 0;
    while (pos < n) {
        if (n - pos <= target_bytes + (target_bytes >> 2)) {
            chunks.push_back(WorkChunk{s + pos, n - pos, allow_special});
            break;
        }
        size_t k = pos + target_bytes;
        size_t found = 0;
        while (k < n) {
            const void* nl = std::memchr(s + k - 1, '\n', n - (k - 1));
            if (!nl) break;
            size_t nl_idx = (size_t)((const char*)nl - s);
            size_t cut = nl_idx + 1;
            if (cut >= n) break;
            unsigned char nxt = (unsigned char)s[cut];
            // Exact invariant cut: immediately after '\n' when next byte is printable ASCII non-space.
            if (nxt > 0x20 && nxt < 0x7F) {
                found = cut;
                break;
            }
            k = cut + 1;
        }
        if (found == 0) {
            chunks.push_back(WorkChunk{s + pos, n - pos, allow_special});
            break;
        }
        chunks.push_back(WorkChunk{s + pos, found - pos, allow_special});
        pos = found;
    }
}

void Qwen4Tokenizer::encode_chunks_parallel(const std::vector<WorkChunk>& chunks,
                                            std::vector<int32_t>& out) const {
    if (chunks.empty()) return;
    if (chunks.size() == 1) {
        out.reserve(out.size() + chunks[0].len / 3 + 16);
        tokenize_span_serial(chunks[0].ptr, chunks[0].len, chunks[0].allow_special, out);
        return;
    }
    struct ParCtx {
        const Qwen4Tokenizer* tok;
        const WorkChunk* chunks;
        std::vector<int32_t>* outs;
    };
    std::vector<std::vector<int32_t>> part_outs(chunks.size());
    ParCtx ctx{this, chunks.data(), part_outs.data()};
    global_tok_pool().run(chunks.size(), [](const void* raw_ctx, size_t idx) {
        const ParCtx* c = static_cast<const ParCtx*>(raw_ctx);
        const WorkChunk& wc = c->chunks[idx];
        std::vector<int32_t>& dst = c->outs[idx];
        dst.reserve(wc.len / 3 + 16);
        c->tok->tokenize_span_serial(wc.ptr, wc.len, wc.allow_special, dst);
    }, &ctx);

    size_t add_total = 0;
    for (const auto& po : part_outs) add_total += po.size();
    out.reserve(out.size() + add_total);
    for (const auto& po : part_outs) {
        out.insert(out.end(), po.begin(), po.end());
    }
}

void Qwen4Tokenizer::tokenize_segment(const std::string& text, bool allow_special, std::vector<int32_t>& out) const {
    if (text.empty()) return;
    static constexpr size_t kParallelMinBytes = 32768;
    if (text.size() < kParallelMinBytes) {
        out.reserve(out.size() + text.size() / 3 + 16);
        tokenize_span_serial(text.data(), text.size(), allow_special, out);
        return;
    }
    size_t nth = global_tok_pool().concurrency();
    size_t target = std::max<size_t>(16384, text.size() / (nth * 3));
    std::vector<WorkChunk> chunks;
    chunks.reserve(nth * 4);
    append_work_chunks(text.data(), text.size(), allow_special, target, chunks);
    encode_chunks_parallel(chunks, out);
}

std::vector<int32_t> Qwen4Tokenizer::encode_text(const std::string& text, bool allow_special) const {
    std::vector<int32_t> out;
    tokenize_segment(text, allow_special, out);
    return out;
}

std::string Qwen4Tokenizer::decode_one_surface(int32_t id) const {
    if (id < 0 || (size_t)id >= id_to_token_.size()) return std::string();
    return id_to_token_[(size_t)id];
}

std::string Qwen4Tokenizer::decode(const std::vector<int32_t>& ids, bool skip_special) const {
    std::string bytes;
    bytes.reserve(ids.size() * 4);
    for (int32_t id : ids) {
        if (id < 0 || (size_t)id >= id_to_token_.size()) continue;
        if (skip_special && id >= 0 && (size_t)id < skip_special_.size() && skip_special_[(size_t)id]) continue;
        const std::string& surf = id_to_token_[(size_t)id];
        size_t i = 0;
        while (i < surf.size()) {
            uint32_t cp = 0;
            size_t len = utf8_decode_at(surf, i, cp);
            auto it = cp_to_byte_.find(cp);
            if (it != cp_to_byte_.end()) {
                bytes.push_back((char)it->second);
            } else {
                bytes.append(surf, i, len);
            }
            i += len;
        }
    }
    return utf8_decode_replace(bytes);
}

static bool resolve_effort(bool has_enable, bool enable, bool has_effort, const std::string& effort, std::string& out) {
    if (has_effort && !(effort == "xhigh" || effort == "high" || effort == "low" || effort == "off")) return false;
    if (!has_enable) {
        out = has_effort ? effort : "high";
        return true;
    }
    if (enable) {
        if (has_effort && effort == "off") return false;
        out = has_effort ? effort : "high";
        return true;
    } else {
        if (has_effort && effort != "off") return false;
        out = "off";
        return true;
    }
}

static std::string trim_ws(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b) {
        uint32_t cp = 0;
        size_t l = utf8_decode_at(s, a, cp);
        if (!uni::is_space(cp)) break;
        a += l;
    }
    while (b > a) {
        size_t k = b - 1;
        while (k > a && ((unsigned char)s[k] & 0xC0) == 0x80) --k;
        uint32_t cp = 0;
        utf8_decode_at(s, k, cp);
        if (!uni::is_space(cp)) break;
        b = k;
    }
    return s.substr(a, b - a);
}

static std::string rstrip_ws(const std::string& s) {
    size_t b = s.size();
    while (b > 0) {
        size_t k = b - 1;
        while (k > 0 && ((unsigned char)s[k] & 0xC0) == 0x80) --k;
        uint32_t cp = 0;
        utf8_decode_at(s, k, cp);
        if (!uni::is_space(cp)) break;
        b = k;
    }
    return s.substr(0, b);
}

bool Qwen4Tokenizer::encode_chat(const std::vector<ChatMessage>& messages_in,
                                 const ChatTemplateOptions& opts,
                                 std::vector<int32_t>& out_ids,
                                 bool& prompt_ends_with_think,
                                 std::string& err) const {
    std::string effort;
    if (!resolve_effort(opts.has_enable_thinking, opts.enable_thinking,
                        opts.has_reasoning_effort, opts.reasoning_effort, effort)) {
        err = "conflict thinking settings: enable_thinking / reasoning_effort";
        return false;
    }

    std::vector<ChatMessage> msgs = messages_in;
    for (auto& m : msgs) {
        if (m.role == "developer") m.role = "system";
        if (!(m.role == "system" || m.role == "user" || m.role == "assistant" || m.role == "tool")) {
            err = "unsupported message role: " + m.role;
            return false;
        }
    }
    if (!opts.preserve_thinking) {
        int last_user = -1;
        for (size_t i = 0; i < msgs.size(); ++i) if (msgs[i].role == "user") last_user = (int)i;
        for (int i = 0; i < last_user; ++i) {
            if (msgs[i].role == "assistant") {
                msgs[i].has_reasoning_content = false;
                msgs[i].reasoning_content.clear();
            }
        }
    }

    // Reorder consecutive tool result runs to match preceding assistant tool_calls order.
    {
        std::vector<ChatMessage> out;
        std::unordered_map<std::string, std::pair<int, std::string>> id_index;
        size_t i = 0, n = msgs.size();
        while (i < n) {
            if (msgs[i].role == "assistant") {
                id_index.clear();
                int pos = 1;
                for (const auto& tc : msgs[i].tool_calls) {
                    if (!tc.id.empty() && !id_index.count(tc.id)) id_index[tc.id] = {pos, tc.name};
                    ++pos;
                }
                out.push_back(msgs[i]);
                ++i;
                continue;
            }
            if (msgs[i].role != "tool") { out.push_back(msgs[i]); ++i; continue; }
            struct TRun { bool matched; int pos; size_t off; ChatMessage m; };
            std::vector<TRun> run;
            size_t off = 0;
            bool unresolved = false;
            while (i < n && msgs[i].role == "tool") {
                auto it = (!msgs[i].tool_call_id.empty()) ? id_index.find(msgs[i].tool_call_id) : id_index.end();
                if (it == id_index.end()) { unresolved = true; run.push_back({false, 0, off, msgs[i]}); }
                else run.push_back({true, it->second.first, off, msgs[i]});
                ++off; ++i;
            }
            if (unresolved) {
                for (auto& r : run) out.push_back(r.m);
            } else {
                std::stable_sort(run.begin(), run.end(), [](const TRun& a, const TRun& b) {
                    return a.pos != b.pos ? a.pos < b.pos : a.off < b.off;
                });
                for (auto& r : run) out.push_back(r.m);
            }
        }
        msgs.swap(out);
    }

    // Normalize tools.
    std::vector<JVal> tools_norm;
    if (opts.tools && opts.tools->type == JVal::ARR) {
        for (const auto& t : opts.tools->arr) {
            if (t.type != JVal::OBJ) { err = "unsupported tool spec"; return false; }
            const JVal* fn = t.find("function");
            const JVal* ty = t.find("type");
            if (ty && ty->type == JVal::STR && ty->str == "function" && fn) {
                tools_norm.push_back(t);
            } else if (fn) {
                JVal o; o.type = JVal::OBJ;
                JVal tyv; tyv.type = JVal::STR; tyv.str = "function";
                o.obj.emplace_back("type", tyv);
                o.obj.emplace_back("function", *fn);
                tools_norm.push_back(o);
            } else {
                JVal o; o.type = JVal::OBJ;
                JVal tyv; tyv.type = JVal::STR; tyv.str = "function";
                o.obj.emplace_back("type", tyv);
                o.obj.emplace_back("function", t);
                tools_norm.push_back(o);
            }
        }
    }
    int tools_target = tools_norm.empty() ? -1 : 0;

    // Insert effort instruction system message (always, for valid efforts).
    {
        ChatMessage sm;
        sm.role = "system";
        sm.content = "Reasoning effort is set to " + effort + ".";
        msgs.insert(msgs.begin(), sm);
    }

    struct Seg { std::string text; bool allow_special; };
    std::vector<Seg> segs;
    auto add_sp = [&](const std::string& t) { if (!t.empty()) segs.push_back({t, true}); };
    auto add_dt = [&](const std::string& t) { if (!t.empty()) segs.push_back({t, false}); };

    auto render_tools_block = [&]() {
        add_sp("# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
               "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
        for (const auto& t : tools_norm) {
            add_dt(json_dump_py(t));
            add_sp("\n");
        }
        add_sp("</tools>\n\nIf you choose to call a function, use exactly this format:\n");
        add_sp("<tool_call>\n");
        add_dt("<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n");
        add_sp("</tool_call>");
    };

    auto render_tool_call = [&](const ChatToolCall& tc) {
        add_sp("<tool_call>\n");
        std::string body = "<function=" + tc.name + ">\n";
        if (tc.arguments.type == JVal::OBJ) {
            for (const auto& kv : tc.arguments.obj) {
                std::string val;
                if (kv.second.type == JVal::STR) val = kv.second.str;
                else val = json_dump_py(kv.second);
                body += "<parameter=" + kv.first + ">\n" + val + "\n</parameter>\n";
            }
        }
        body += "</function>\n";
        add_dt(body);
        add_sp("</tool_call>");
    };

    for (size_t idx = 0; idx < msgs.size(); ++idx) {
        const auto& m = msgs[idx];
        const std::string& role = m.role;
        if (role == "system") {
            add_sp("<|im_start|>system\n");
            std::string content = m.content;
            if (!content.empty()) add_dt(content);
            if ((int)idx == tools_target && !tools_norm.empty()) {
                if (!content.empty()) add_sp("\n\n");
                render_tools_block();
            }
            add_sp("<|im_end|>\n");
        } else if (role == "user") {
            add_sp("<|im_start|>user\n");
            if (!m.parts.empty()) {
                for (const auto& pt : m.parts) {
                    if (pt.kind == ChatContentPart::TEXT) {
                        if (!pt.text.empty()) add_dt(pt.text);
                    } else if (pt.kind == ChatContentPart::IMAGE) {
                        add_sp("<|vision_start|><|image_pad|><|vision_end|>");
                    } else if (pt.kind == ChatContentPart::VIDEO) {
                        add_sp("<|vision_start|><|video_pad|><|vision_end|>");
                    }
                }
            } else if (!m.content.empty()) {
                add_dt(m.content);
            }
            add_sp("<|im_end|>\n");
        } else if (role == "tool") {
            add_sp("<|im_start|>tool\n");
            if (!m.content.empty()) add_dt(m.content);
            add_sp("\n<|im_end|>\n");
        } else if (role == "assistant") {
            add_sp("<|im_start|>assistant\n");
            add_sp("<think>");
            std::string reasoning = m.has_reasoning_content ? trim_ws(m.reasoning_content) : std::string();
            if (!reasoning.empty()) add_dt(reasoning);
            add_sp("</think>");
            std::string content = trim_ws(m.content);
            if (!content.empty()) add_dt(content);
            for (const auto& tc : m.tool_calls) render_tool_call(tc);
            add_sp("<|im_end|>");
            add_sp("\n");
        }
    }
    if (opts.add_generation_prompt) {
        add_sp("<|im_start|>assistant\n");
        add_sp("<think>");
        if (effort == "off") add_sp("</think>");
    }

    out_ids.clear();
    size_t total_seg_bytes = 0;
    for (const auto& seg : segs) total_seg_bytes += seg.text.size();
    if (total_seg_bytes >= 32768) {
        size_t nth = global_tok_pool().concurrency();
        size_t target = std::max<size_t>(16384, total_seg_bytes / (nth * 3));
        std::vector<WorkChunk> chunks;
        chunks.reserve(segs.size() + nth * 4);
        for (const auto& seg : segs) {
            if (seg.text.empty()) continue;
            append_work_chunks(seg.text.data(), seg.text.size(), seg.allow_special, target, chunks);
        }
        encode_chunks_parallel(chunks, out_ids);
    } else {
        out_ids.reserve(total_seg_bytes / 3 + 32);
        for (const auto& seg : segs) {
            if (seg.text.empty()) continue;
            tokenize_span_serial(seg.text.data(), seg.text.size(), seg.allow_special, out_ids);
        }
    }
    prompt_ends_with_think = false;
    if (!out_ids.empty()) {
        if (out_ids.back() == id_think_start) prompt_ends_with_think = true;
        else if (out_ids.size() >= 2 && out_ids[out_ids.size() - 2] == id_think_start && out_ids.back() == 198) prompt_ends_with_think = true;
    }
    return true;
}

// ============================================================================
// Binary Unix-socket IPC protocol (matches IpcReqHdr / IpcStatsPkt in q4_engine.cu)
// ============================================================================
struct __attribute__((packed)) IpcReqHdr {
    uint32_t max_tokens;
    float    temp;
    float    top_p;
    int32_t  top_k;
    uint64_t seed;
    uint32_t eos_id;
    uint32_t rsm_mode;
    uint32_t prompt_len;
    float    presence_penalty;
    uint64_t cache_salt;
    uint32_t flags;
};
static_assert(sizeof(IpcReqHdr) == 52, "IpcReqHdr must match python <IffiQIIIfQI (52 bytes)");

struct FirstTokLogprob {
    int32_t id = 0;
    float logprob = 0.0f;
};

struct IpcStats {
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    double wait_ms = 0.0;
    bool saw_batch = false;
    int32_t draft_steps = 0;
    int32_t draft_tokens = 0;
    int32_t accepted_tokens = 0;
    int32_t prefix_queries = 0;
    int32_t prefix_hits = 0;
    int32_t sam_bypass_steps = 0;
    std::array<int32_t, 32> accepted_per_pos{};
    bool has_prompt_lps = false;
    std::vector<float> prompt_lps;
    bool has_first_lps = false;
    std::vector<FirstTokLogprob> first_lps;
    // IPC flag 16: one record per generated token, appended before the token is passed on.
    std::vector<std::vector<FirstTokLogprob>> tok_lps;
    // IPC end packet -2: KV reclaimer took the slot under memory pressure (no stats follow).
    bool evicted = false;
};

struct IpcParams {
    int32_t max_tokens = 1;
    float temp = 1.0f;
    float top_p = 0.95f;
    int32_t top_k = 20;
    uint64_t seed = 0;
    uint32_t eos_id = 248046;
    uint32_t rsm_mode = 0;
    float presence_penalty = 0.0f;
    uint64_t cache_salt = 0;
    uint32_t flags = 0;
    int priority = 0;
    double yield_ms = 0.0;
    const std::vector<uint8_t>* vis_payload = nullptr;
    float repetition_penalty = 1.0f;
};

static double monotonic_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static bool send_all_fd(int fd, const void* buf, size_t len) {
    const char* p = reinterpret_cast<const char*>(buf);
    size_t sent = 0;
    bool have_deadline = false;
    std::chrono::steady_clock::time_point deadline{};
    while (sent < len) {
        ssize_t n = ::send(fd, p + sent, len - sent, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK) {
                const auto now = std::chrono::steady_clock::now();
                if (!have_deadline) {
                    deadline = now + std::chrono::seconds(30);
                    have_deadline = true;
                }
                const auto rem_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                    deadline - now).count();
                if (rem_ms > 0) {
                    pollfd pfd{fd, POLLOUT, 0};
                    int pr = ::poll(&pfd, 1, static_cast<int>(std::min<int64_t>(rem_ms, 5000)));
                    if (pr > 0 && (pfd.revents & POLLOUT) &&
                        !(pfd.revents & (POLLERR | POLLHUP | POLLNVAL))) {
                        continue;
                    }
                    if (pr == 0) continue;
                }
            }
            return false;
        }
        if (n == 0) return false;
        sent += (size_t)n;
        have_deadline = false;
    }
    return true;
}
static bool send_all_fd(int fd, const std::string& s) { return send_all_fd(fd, s.data(), s.size()); }

using TokenCallback = std::function<bool(const std::vector<int32_t>&)>;

// Returns true on normal completion (stats filled). On client abort/error returns false with err set.
static bool ipc_generate(const std::string& sock_path,
                         const std::vector<int32_t>& prompt_ids,
                         const IpcParams& params,
                         int client_fd,
                         const TokenCallback& token_cb,
                         IpcStats& stats,
                         std::string& err) {
    int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) { err = "socket(AF_UNIX) failed"; return false; }
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    if (sock_path.size() >= sizeof(addr.sun_path)) {
        ::close(fd);
        err = "ipc sock path too long";
        return false;
    }
    std::snprintf(addr.sun_path, sizeof(addr.sun_path), "%s", sock_path.c_str());
    bool connected = false;
    for (int tries = 0; tries < 600; ++tries) {
        if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0) {
            connected = true;
            break;
        }
        if (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    if (!connected) {
        err = std::string("connect(") + sock_path + ") failed: " + std::strerror(errno);
        ::close(fd);
        return false;
    }

    IpcReqHdr hdr{};
    hdr.max_tokens = (uint32_t)params.max_tokens;
    hdr.temp = params.temp;
    hdr.top_p = params.top_p;
    hdr.top_k = params.top_k;
    hdr.seed = params.seed;
    hdr.eos_id = params.eos_id;
    hdr.rsm_mode = params.rsm_mode;
    hdr.prompt_len = (uint32_t)prompt_ids.size();
    hdr.presence_penalty = params.presence_penalty;
    hdr.cache_salt = params.cache_salt;
    const bool send_rep_pen = std::fabs(params.repetition_penalty - 1.0f) > 1e-6f;
    hdr.flags = params.flags | (send_rep_pen ? 512u : 0u);

    if (!send_all_fd(fd, &hdr, sizeof(hdr))) {
        err = "IPC send hdr failed";
        ::close(fd);
        return false;
    }
    if (!prompt_ids.empty()) {
        if (!send_all_fd(fd, prompt_ids.data(), prompt_ids.size() * sizeof(int32_t))) {
            err = "IPC send prompt failed";
            ::close(fd);
            return false;
        }
    }
    if (params.vis_payload && !params.vis_payload->empty()) {
        if (!send_all_fd(fd, params.vis_payload->data(), params.vis_payload->size())) {
            err = "IPC send vision payload failed";
            ::close(fd);
            return false;
        }
    }
    if (send_rep_pen) {
        if (!send_all_fd(fd, &params.repetition_penalty, sizeof(float))) {
            err = "IPC send repetition_penalty failed";
            ::close(fd);
            return false;
        }
    }

    auto abort_client = [&]() -> bool {
        if (client_fd < 0) return false;
        char b = 0;
        ssize_t r = ::recv(client_fd, &b, 1, MSG_PEEK | MSG_DONTWAIT);
        if (r == 0) return true;
        if (r < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return true;
        return false;
    };
    auto abort_now = [&]() {
        ::shutdown(fd, SHUT_RDWR);
        ::close(fd);
    };

    std::string rx;
    rx.reserve(65536);
    auto need_bytes = [&](size_t n) -> bool {
        while (rx.size() < n) {
            pollfd pfd;
            pfd.fd = fd;
            pfd.events = POLLIN;
            pfd.revents = 0;
            int pr = ::poll(&pfd, 1, 50);
            if (pr == 0) {
                if (abort_client()) { err = "client disconnected"; abort_now(); return false; }
                continue;
            }
            if (pr < 0) {
                if (errno == EINTR) continue;
                err = "IPC poll failed";
                abort_now();
                return false;
            }
            if (pfd.revents & (POLLIN | POLLHUP | POLLERR)) {
                char tmp[65536];
                ssize_t r = ::recv(fd, tmp, sizeof(tmp), 0);
                if (r < 0) {
                    if (errno == EINTR) continue;
                    err = "IPC recv failed";
                    abort_now();
                    return false;
                }
                if (r == 0) { err = "IPC socket closed unexpectedly"; abort_now(); return false; }
                rx.append(tmp, (size_t)r);
            }
        }
        return true;
    };

    bool done = false;
    float end_prefill = 0.0f, end_step = 0.0f;
    std::vector<int32_t> burst;
    // The engine sends records only when flags 8 and 16 are both set.
    const bool tok_lp_records = (params.flags & 24u) == 24u;
    while (!done) {
        if (!need_bytes(12)) return false;
        const unsigned char* p = reinterpret_cast<const unsigned char*>(rx.data());
        int32_t tok = 0;
        float pms = 0.0f, sms = 0.0f;
        std::memcpy(&tok, p, 4);
        std::memcpy(&pms, p + 4, 4);
        std::memcpy(&sms, p + 8, 4);
        rx.erase(0, 12);
        if (tok == -2) {
            stats.evicted = true;
            done = true;
            break;
        }
        if (tok < 0) {
            end_prefill = pms;
            end_step = sms;
            done = true;
            break;
        }
        burst.clear();
        burst.push_back(tok);
        if (tok_lp_records) {
            // Flag 16: uint32 n, then n (int32 id, float logprob) for this token; one token per burst.
            if (!need_bytes(4)) return false;
            uint32_t n_lp = 0;
            std::memcpy(&n_lp, rx.data(), 4);
            rx.erase(0, 4);
            if (n_lp > 64) { err = "IPC token logprob record out of range"; abort_now(); return false; }
            if (n_lp > 0 && !need_bytes((size_t)n_lp * 8)) return false;
            std::vector<FirstTokLogprob> rec(n_lp);
            for (uint32_t i = 0; i < n_lp; ++i) {
                std::memcpy(&rec[i].id, rx.data() + (size_t)i * 8, 4);
                std::memcpy(&rec[i].logprob, rx.data() + (size_t)i * 8 + 4, 4);
            }
            if (n_lp > 0) rx.erase(0, (size_t)n_lp * 8);
            stats.tok_lps.push_back(std::move(rec));
            if (!token_cb(burst)) {
                err = "client write failed";
                abort_now();
                return false;
            }
            if (abort_client()) {
                err = "client disconnected";
                abort_now();
                return false;
            }
            continue;
        }
        // Consume any additional token packets already buffered in rx.
        while (rx.size() >= 12) {
            const unsigned char* q = reinterpret_cast<const unsigned char*>(rx.data());
            int32_t tok2 = 0;
            float p2 = 0.0f, s2 = 0.0f;
            std::memcpy(&tok2, q, 4);
            std::memcpy(&p2, q + 4, 4);
            std::memcpy(&s2, q + 8, 4);
            rx.erase(0, 12);
            if (tok2 == -2) {
                stats.evicted = true;
                done = true;
                break;
            }
            if (tok2 < 0) {
                end_prefill = p2;
                end_step = s2;
                done = true;
                break;
            }
            burst.push_back(tok2);
        }
        if (!token_cb(burst)) {
            err = "client write failed";
            abort_now();
            return false;
        }
        if (abort_client()) {
            err = "client disconnected";
            abort_now();
            return false;
        }
    }
    if (stats.evicted) {
        err = "KV memory reclaimed; retry later";
        abort_now();
        return false;
    }
    stats.prefill_ms = end_prefill;
    stats.decode_ms = end_step;

    // Read IpcStatsPkt: 38 int32 = 152 bytes.
    if (!need_bytes(152)) return false;
    {
        const unsigned char* p = reinterpret_cast<const unsigned char*>(rx.data());
        int32_t vals[38];
        std::memcpy(vals, p, 152);
        rx.erase(0, 152);
        stats.draft_steps = vals[0];
        stats.draft_tokens = vals[1];
        stats.accepted_tokens = vals[2];
        stats.prefix_queries = vals[3];
        stats.prefix_hits = vals[4];
        stats.sam_bypass_steps = vals[5];
        for (int i = 0; i < 32; ++i) stats.accepted_per_pos[(size_t)i] = vals[6 + i];
    }
    if (params.flags & 1u) {
        if (!need_bytes(4)) return false;
        uint32_t n_lps = 0;
        std::memcpy(&n_lps, rx.data(), 4);
        rx.erase(0, 4);
        size_t need = (size_t)n_lps * 4;
        if (n_lps > 0 && !need_bytes(need)) return false;
        stats.has_prompt_lps = true;
        stats.prompt_lps.resize(n_lps);
        if (n_lps > 0) {
            std::memcpy(stats.prompt_lps.data(), rx.data(), need);
            rx.erase(0, need);
        }
    }
    if (params.flags & 8u) {
        if (!need_bytes(4)) return false;
        uint32_t n_first = 0;
        std::memcpy(&n_first, rx.data(), 4);
        rx.erase(0, 4);
        size_t need = (size_t)n_first * 8;
        if (n_first > 0 && !need_bytes(need)) return false;
        stats.has_first_lps = true;
        stats.first_lps.resize(n_first);
        for (uint32_t i = 0; i < n_first; ++i) {
            std::memcpy(&stats.first_lps[i].id, rx.data() + (size_t)i * 8, 4);
            std::memcpy(&stats.first_lps[i].logprob, rx.data() + (size_t)i * 8 + 4, 4);
        }
        if (need > 0) rx.erase(0, need);
    }
    ::shutdown(fd, SHUT_RDWR);
    ::close(fd);
    return true;
}

// OpenAI chat logprob entries for lps[from, lps.size()): {token, logprob, bytes, top_logprobs}.
static std::string chat_logprob_items(const Qwen4Tokenizer& tok,
                                      const std::vector<std::vector<FirstTokLogprob>>& lps,
                                      size_t from, int top_n) {
    auto item = [&](const FirstTokLogprob& e) {
        std::string t_txt = tok.decode({e.id}, false);
        char fbuf[64];
        if (!std::isfinite((double)e.logprob)) std::snprintf(fbuf, sizeof(fbuf), "null");
        else std::snprintf(fbuf, sizeof(fbuf), "%.8g", (double)e.logprob);
        std::string js = "{\"token\":\"" + json_escape(t_txt) + "\",\"logprob\":" + fbuf + ",\"bytes\":[";
        for (size_t bi = 0; bi < t_txt.size(); ++bi) {
            if (bi) js.push_back(',');
            js += std::to_string((int)(unsigned char)t_txt[bi]);
        }
        js.push_back(']');
        return js;
    };
    std::string out;
    for (size_t k = from; k < lps.size(); ++k) {
        const auto& l = lps[k];
        if (k > from) out.push_back(',');
        out += item(l[0]) + ",\"top_logprobs\":[";
        size_t lim = std::min<size_t>(l.size(), 1 + (size_t)top_n);
        for (size_t i = 1; i < lim; ++i) {
            if (i > 1) out.push_back(',');
            out += item(l[i]) + "}";
        }
        out += "]}";
    }
    return out;
}

// Checks the flag-16 records against the tokens: "" when every token has a record whose entry 0
// is that token, otherwise the reason.
static std::string check_token_logprobs(const std::vector<int32_t>& gen_ids,
                                        const std::vector<std::vector<FirstTokLogprob>>& lps) {
    if (lps.size() != gen_ids.size()) return "logprobs are not available in this engine configuration (TP=1 with the BF16 lm_head only)";
    for (size_t k = 0; k < lps.size(); ++k) {
        if (lps[k].empty()) return "logprobs are not available in this engine configuration (TP=1 with the BF16 lm_head only)";
        if (lps[k][0].id != gen_ids[k]) return "engine logprobs do not belong to the emitted token";
    }
    return "";
}

// ============================================================================
// Metrics + priority batch slot pool
// ============================================================================
class EngineMetrics {
public:
    std::string model;
    int max_batch = 1;
    std::mutex lock;
    int64_t prompt_tokens = 0;
    int64_t generation_tokens = 0;
    int64_t draft_steps = 0;
    int64_t draft_tokens = 0;
    int64_t accepted_tokens = 0;
    std::array<int64_t, 24> accepted_per_pos{};
    int64_t prefix_queries = 0;
    int64_t prefix_hits = 0;
    int64_t sam_bypass_steps = 0;
    int64_t completed_requests = 0;
    int64_t batched_requests = 0;
    int64_t peak_concurrency = 0;

    void note_concurrency(int active_now) {
        std::lock_guard<std::mutex> g(lock);
        if (active_now > peak_concurrency) peak_concurrency = active_now;
    }
    void record(int prompt_len, int gen_len, const IpcStats& st, bool saw_batch) {
        std::lock_guard<std::mutex> g(lock);
        prompt_tokens += prompt_len;
        generation_tokens += gen_len;
        draft_steps += st.draft_steps;
        draft_tokens += st.draft_tokens;
        accepted_tokens += st.accepted_tokens;
        prefix_queries += st.prefix_queries;
        prefix_hits += st.prefix_hits;
        sam_bypass_steps += st.sam_bypass_steps;
        completed_requests += 1;
        if (saw_batch) batched_requests += 1;
        for (int i = 0; i < 24; ++i) accepted_per_pos[(size_t)i] += st.accepted_per_pos[(size_t)i];
    }
    std::string render_prometheus(int active_requests, int waiting_requests) {
        std::lock_guard<std::mutex> g(lock);
        const std::string& m = model;
        std::string out;
        auto line = [&](const std::string& s) { out += s; out += "\n"; };
        line("# HELP vllm:prompt_tokens_total Number of prefill tokens processed.");
        line("# TYPE vllm:prompt_tokens_total counter");
        line("vllm:prompt_tokens_total{model_name=\"" + m + "\"} " + std::to_string(prompt_tokens) + ".0");
        line("# HELP vllm:generation_tokens_total Number of generation tokens processed.");
        line("# TYPE vllm:generation_tokens_total counter");
        line("vllm:generation_tokens_total{model_name=\"" + m + "\"} " + std::to_string(generation_tokens) + ".0");
        line("# HELP vllm:prefix_cache_queries_total Number of prefix cache token queries.");
        line("# TYPE vllm:prefix_cache_queries_total counter");
        line("vllm:prefix_cache_queries_total{model_name=\"" + m + "\"} " + std::to_string(prefix_queries) + ".0");
        line("# HELP vllm:prefix_cache_hits_total Number of prefix cache token hits.");
        line("# TYPE vllm:prefix_cache_hits_total counter");
        line("vllm:prefix_cache_hits_total{model_name=\"" + m + "\"} " + std::to_string(prefix_hits) + ".0");
        line("# HELP vllm:spec_decode_num_drafts_total Number of speculative decoding draft steps.");
        line("# TYPE vllm:spec_decode_num_drafts_total counter");
        line("vllm:spec_decode_num_drafts_total{model_name=\"" + m + "\"} " + std::to_string(draft_steps) + ".0");
        line("# HELP vllm:spec_decode_num_draft_tokens_total Number of speculative draft tokens proposed.");
        line("# TYPE vllm:spec_decode_num_draft_tokens_total counter");
        line("vllm:spec_decode_num_draft_tokens_total{model_name=\"" + m + "\"} " + std::to_string(draft_tokens) + ".0");
        line("# HELP vllm:spec_decode_num_accepted_tokens_total Number of speculative draft tokens accepted.");
        line("# TYPE vllm:spec_decode_num_accepted_tokens_total counter");
        line("vllm:spec_decode_num_accepted_tokens_total{model_name=\"" + m + "\"} " + std::to_string(accepted_tokens) + ".0");
        line("# HELP vllm:spec_decode_num_accepted_tokens_per_pos_total Accepted tokens per draft position.");
        line("# TYPE vllm:spec_decode_num_accepted_tokens_per_pos_total counter");
        for (int pos = 0; pos < 24; ++pos) {
            line("vllm:spec_decode_num_accepted_tokens_per_pos_total{model_name=\"" + m +
                 "\",position=\"" + std::to_string(pos) + "\"} " + std::to_string(accepted_per_pos[(size_t)pos]) + ".0");
        }
        line("# HELP q4_engine:sam_bypass_steps_total Dual-SAM suffix bypass steps.");
        line("# TYPE q4_engine:sam_bypass_steps_total counter");
        line("q4_engine:sam_bypass_steps_total{model_name=\"" + m + "\"} " + std::to_string(sam_bypass_steps) + ".0");
        line("# HELP q4_batch:max_batch Configured maximum continuous batch size.");
        line("# TYPE q4_batch:max_batch gauge");
        line("q4_batch:max_batch{model_name=\"" + m + "\"} " + std::to_string(max_batch) + ".0");
        line("# HELP q4_batch:active_requests Currently active concurrent IPC requests.");
        line("# TYPE q4_batch:active_requests gauge");
        line("q4_batch:active_requests{model_name=\"" + m + "\"} " + std::to_string(active_requests) + ".0");
        line("# HELP q4_batch:waiting_requests Queued HTTP requests waiting for a free batch slot.");
        line("# TYPE q4_batch:waiting_requests gauge");
        line("q4_batch:waiting_requests{model_name=\"" + m + "\"} " + std::to_string(waiting_requests) + ".0");
        line("# HELP q4_batch:peak_concurrency Peak observed concurrent IPC requests.");
        line("# TYPE q4_batch:peak_concurrency gauge");
        line("q4_batch:peak_concurrency{model_name=\"" + m + "\"} " + std::to_string(peak_concurrency) + ".0");
        line("# HELP q4_batch:completed_requests_total Completed HTTP requests.");
        line("# TYPE q4_batch:completed_requests_total counter");
        line("q4_batch:completed_requests_total{model_name=\"" + m + "\"} " + std::to_string(completed_requests) + ".0");
        line("# HELP q4_batch:batched_requests_total Requests executed concurrently (B >= 2).");
        line("# TYPE q4_batch:batched_requests_total counter");
        line("q4_batch:batched_requests_total{model_name=\"" + m + "\"} " + std::to_string(batched_requests) + ".0");
        return out;
    }
};

class PrioritySlotPool {
public:
    explicit PrioritySlotPool(int max_batch) {
        if (max_batch < 1) max_batch = 1;
        if (max_batch > 64) max_batch = 64;
        max_batch_ = max_batch;
    }
    std::pair<int, int> snapshot() {
        std::lock_guard<std::mutex> g(mu_);
        return {active_, (int)waiters_.size()};
    }
    double acquire(int priority) {
        double t0 = monotonic_ms();
        std::unique_lock<std::mutex> lk(mu_);
        uint64_t my_seq = ++seq_;
        waiters_.push_back({priority, my_seq});
        while (true) {
            std::sort(waiters_.begin(), waiters_.end(), [](const Waiter& a, const Waiter& b) {
                return a.priority != b.priority ? a.priority < b.priority : a.seq < b.seq;
            });
            bool front = !waiters_.empty() && waiters_.front().seq == my_seq;
            if (front && active_ < max_batch_) {
                waiters_.erase(waiters_.begin());
                active_ += 1;
                return monotonic_ms() - t0;
            }
            cv_.wait(lk);
        }
    }
    void release() {
        std::lock_guard<std::mutex> g(mu_);
        if (!waiters_.empty()) {
            // The next waiter will increment active_ when it acquires.
            active_ = std::max(0, active_ - 1);
        } else {
            active_ = std::max(0, active_ - 1);
        }
        cv_.notify_all();
    }
private:
    struct Waiter { int priority; uint64_t seq; };
    int max_batch_ = 1;
    int active_ = 0;
    uint64_t seq_ = 0;
    std::vector<Waiter> waiters_;
    std::mutex mu_;
    std::condition_variable cv_;
};

// ============================================================================
// HTTP helpers
// ============================================================================
static std::string lower_ascii(std::string s) {
    for (char& c : s) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
    return s;
}
static std::string trim_ascii(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
    return s.substr(a, b - a);
}

static bool send_json(int fd, int status, const char* status_text, const std::string& body) {
    char hdr[320];
    int n = std::snprintf(hdr, sizeof(hdr),
                          "HTTP/1.1 %d %s\r\n"
                          "Content-Type: application/json; charset=utf-8\r\n"
                          "Content-Length: %zu\r\n"
                          "Access-Control-Allow-Origin: *\r\n"
                          "Connection: close\r\n\r\n",
                          status, status_text, body.size());
    if (n <= 0) return false;
    return send_all_fd(fd, hdr, (size_t)n) && send_all_fd(fd, body);
}

static bool send_text(int fd, int status, const char* status_text, const char* ctype, const std::string& body) {
    char hdr[384];
    int n = std::snprintf(hdr, sizeof(hdr),
                          "HTTP/1.1 %d %s\r\n"
                          "Content-Type: %s\r\n"
                          "Content-Length: %zu\r\n"
                          "Access-Control-Allow-Origin: *\r\n"
                          "Connection: close\r\n\r\n",
                          status, status_text, ctype, body.size());
    if (n <= 0) return false;
    return send_all_fd(fd, hdr, (size_t)n) && send_all_fd(fd, body);
}

static bool send_sse_headers(int fd) {
    const char* hdr =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache, no-transform\r\n"
        "X-Accel-Buffering: no\r\n"
        "Transfer-Encoding: chunked\r\n"
        "Connection: close\r\n"
        "Access-Control-Allow-Origin: *\r\n\r\n";
    return send_all_fd(fd, hdr, std::strlen(hdr));
}

static bool send_sse_chunk(int fd, const char* data, size_t len) {
    if (len == 0) return true;
    char hdr[32];
    int n = std::snprintf(hdr, sizeof(hdr), "%zx\r\n", len);
    if (n <= 0) return false;
    std::string frame;
    frame.reserve((size_t)n + len + 2);
    frame.append(hdr, (size_t)n);
    frame.append(data, len);
    frame.append("\r\n", 2);
    return send_all_fd(fd, frame.data(), frame.size());
}

static bool send_sse_chunk(int fd, const std::string& s) {
    return send_sse_chunk(fd, s.data(), s.size());
}

static bool send_sse_end(int fd) {
    return send_all_fd(fd, "0\r\n\r\n", 5);
}

static std::string make_error_body(const std::string& msg, const std::string& type = "invalid_request_error") {
    return "{\"error\":{\"message\":\"" + json_escape(msg) + "\",\"type\":\"" + type + "\"}}";
}

static std::string make_evict_body() {
    static const char* kMsg =
        "Memory ran short and this request held the largest context, so the engine gave its "
        "KV memory back. Retry after the Retry-After delay; the prompt will be read in full.";
    return std::string("{\"error\":{\"message\":\"") + kMsg +
           "\",\"type\":\"rate_limit_error\",\"param\":null,\"code\":\"server_busy\"}}";
}

static bool send_evicted_json(int fd) {
    static const int retry_after = []() {
        const char* e = std::getenv("Q4_EVICT_RETRY_AFTER_S");
        int v = (e && *e) ? std::atoi(e) : 5;
        return v >= 1 ? v : 1;
    }();
    std::string body = make_evict_body();
    char hdr[384];
    int n = std::snprintf(hdr, sizeof(hdr),
                          "HTTP/1.1 429 Too Many Requests\r\n"
                          "Content-Type: application/json; charset=utf-8\r\n"
                          "Content-Length: %zu\r\n"
                          "Retry-After: %d\r\n"
                          "x-should-retry: true\r\n"
                          "Access-Control-Allow-Origin: *\r\n"
                          "Connection: close\r\n\r\n",
                          body.size(), retry_after);
    if (n <= 0) return false;
    return send_all_fd(fd, hdr, (size_t)n) && send_all_fd(fd, body);
}

struct HttpRequest {
    std::string method;
    std::string path;
    std::string query;
    std::string body;
};

static bool parse_http_request(int fd, HttpRequest& req) {
    std::string buf;
    char tmp[16384];
    size_t hdr_end = std::string::npos;
    while (hdr_end == std::string::npos) {
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n < 0) { if (errno == EINTR) continue; return false; }
        if (n == 0) return false;
        buf.append(tmp, (size_t)n);
        hdr_end = buf.find("\r\n\r\n");
        if (buf.size() > (1u << 20)) return false;
    }
    std::string head = buf.substr(0, hdr_end);
    std::string body = buf.substr(hdr_end + 4);

    size_t line_end = head.find("\r\n");
    std::string req_line = head.substr(0, line_end == std::string::npos ? head.size() : line_end);
    size_t sp1 = req_line.find(' ');
    if (sp1 == std::string::npos) return false;
    req.method = req_line.substr(0, sp1);
    size_t sp2 = req_line.find(' ', sp1 + 1);
    std::string target = req_line.substr(sp1 + 1, sp2 == std::string::npos ? std::string::npos : sp2 - sp1 - 1);
    size_t qpos = target.find('?');
    if (qpos == std::string::npos) { req.path = target; req.query.clear(); }
    else { req.path = target.substr(0, qpos); req.query = target.substr(qpos + 1); }

    size_t content_length = 0;
    bool expect_continue = false;
    bool is_chunked = false;
    size_t pos = (line_end == std::string::npos) ? head.size() : line_end + 2;
    while (pos < head.size()) {
        size_t next = head.find("\r\n", pos);
        std::string line = head.substr(pos, next == std::string::npos ? std::string::npos : next - pos);
        size_t colon = line.find(':');
        if (colon != std::string::npos) {
            std::string key = lower_ascii(line.substr(0, colon));
            std::string val = trim_ascii(line.substr(colon + 1));
            if (key == "content-length") {
                content_length = (size_t)std::strtoull(val.c_str(), nullptr, 10);
            } else if (key == "expect") {
                if (lower_ascii(val).find("100-continue") != std::string::npos)
                    expect_continue = true;
            } else if (key == "transfer-encoding") {
                if (lower_ascii(val).find("chunked") != std::string::npos)
                    is_chunked = true;
            }
        }
        if (next == std::string::npos) break;
        pos = next + 2;
    }
    // 64 MiB body cap so full 1M-context JSON payloads are never rejected.
    constexpr size_t kMaxBody = 64u << 20;
    if (!is_chunked && content_length > kMaxBody) return false;
    if (expect_continue && (is_chunked ? body.empty() : body.size() < content_length)) {
        if (!send_all_fd(fd, "HTTP/1.1 100 Continue\r\n\r\n", 25)) return false;
    }
    if (is_chunked) {
        std::string decoded;
        size_t cursor = 0;
        auto recv_more = [&]() -> bool {
            if (cursor > 65536) {
                body.erase(0, cursor);
                cursor = 0;
            }
            while (true) {
                ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
                if (n < 0) { if (errno == EINTR) continue; return false; }
                if (n == 0) return false;
                body.append(tmp, (size_t)n);
                return true;
            }
        };
        while (true) {
            size_t crlf = std::string::npos;
            while ((crlf = body.find("\r\n", cursor)) == std::string::npos) {
                if (body.size() - cursor > 1024) return false;
                if (!recv_more()) return false;
            }
            std::string sz_line = body.substr(cursor, crlf - cursor);
            cursor = crlf + 2;
            size_t semi = sz_line.find(';');
            if (semi != std::string::npos) sz_line.resize(semi);
            while (!sz_line.empty() && (sz_line.front() == ' ' || sz_line.front() == '\t')) sz_line.erase(sz_line.begin());
            while (!sz_line.empty() && (sz_line.back() == ' ' || sz_line.back() == '\t')) sz_line.pop_back();
            if (sz_line.empty()) return false;
            char* endp = nullptr;
            errno = 0;
            unsigned long long chunk_len = std::strtoull(sz_line.c_str(), &endp, 16);
            if (errno != 0 || endp != sz_line.c_str() + sz_line.size()) return false;
            if (chunk_len == 0) {
                // Consume optional trailer headers terminated by an empty CRLF line.
                while (true) {
                    size_t tcrlf = std::string::npos;
                    while ((tcrlf = body.find("\r\n", cursor)) == std::string::npos) {
                        if (body.size() - cursor > 65536) return false;
                        if (!recv_more()) return false;
                    }
                    if (tcrlf == cursor) {
                        cursor = tcrlf + 2;
                        break;
                    }
                    cursor = tcrlf + 2;
                }
                break;
            }
            if (chunk_len > kMaxBody || decoded.size() > kMaxBody - (size_t)chunk_len) return false;
            while (body.size() - cursor < (size_t)chunk_len + 2) {
                if (!recv_more()) return false;
            }
            decoded.append(body.data() + cursor, (size_t)chunk_len);
            cursor += (size_t)chunk_len;
            if (body[cursor] != '\r' || body[cursor + 1] != '\n') return false;
            cursor += 2;
        }
        req.body = std::move(decoded);
        return true;
    }
    while (body.size() < content_length) {
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n < 0) { if (errno == EINTR) continue; return false; }
        if (n == 0) return false;
        body.append(tmp, (size_t)n);
    }
    if (body.size() > content_length) body.resize(content_length);
    req.body = std::move(body);
    return true;
}

struct EncodedVisual {
    bool is_video = false;
    uint32_t llm_t = 1;
    uint32_t llm_h = 0;
    uint32_t llm_w = 0;
    uint32_t n_vis = 0;
    uint64_t content_hash = 1;
    std::vector<double> pair_timestamps_s;
    std::vector<uint16_t> embeds_bf16;
};

struct VisionClient {
    std::string vis_sock_path;
    std::mutex mu;
    struct CacheEntry {
        uint64_t key = 0;
        EncodedVisual val;
    };
    std::vector<CacheEntry> lru;
    static constexpr size_t kCap = 64;

    static bool recv_all_fd(int fd, void* dst, size_t len) {
        uint8_t* p = reinterpret_cast<uint8_t*>(dst);
        size_t got = 0;
        while (got < len) {
            ssize_t r = ::recv(fd, p + got, len - got, 0);
            if (r < 0) { if (errno == EINTR) continue; return false; }
            if (r == 0) return false;
            got += static_cast<size_t>(r);
        }
        return true;
    }

    bool encode_preprocessed(const q4_media::PreprocessedVisual& pv, bool is_video,
                             EncodedVisual& out, std::string& err) {
        const uint64_t key = pv.content_hash ^ (is_video ? 0x9e3779b97f4a7c15ULL : 0ULL);
        {
            std::lock_guard<std::mutex> lk(mu);
            for (auto it = lru.begin(); it != lru.end(); ++it) {
                if (it->key == key) {
                    out = it->val;
                    CacheEntry ce = std::move(*it);
                    lru.erase(it);
                    lru.push_back(std::move(ce));
                    return true;
                }
            }
        }
        int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
        if (fd < 0) { err = "vision socket() failed"; return false; }
        sockaddr_un addr{};
        addr.sun_family = AF_UNIX;
        if (vis_sock_path.size() >= sizeof(addr.sun_path)) {
            ::close(fd);
            err = "vision sock path too long";
            return false;
        }
        std::snprintf(addr.sun_path, sizeof(addr.sun_path), "%s", vis_sock_path.c_str());
        if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
            err = "vision encoder connect(" + vis_sock_path + ") failed: " + std::strerror(errno);
            ::close(fd);
            return false;
        }
        uint32_t req_hdr[4] = {0x51345653u, pv.grid_t, pv.grid_h, pv.grid_w};
        if (!send_all_fd(fd, req_hdr, sizeof(req_hdr)) ||
            !send_all_fd(fd, pv.pixel_values_bf16.data(), pv.pixel_values_bf16.size() * sizeof(uint16_t))) {
            ::close(fd);
            err = "vision encoder IPC send failed";
            return false;
        }
        uint32_t resp_hdr[4] = {};
        if (!recv_all_fd(fd, resp_hdr, sizeof(resp_hdr))) {
            ::close(fd);
            err = "vision encoder IPC recv hdr failed";
            return false;
        }
        if (resp_hdr[0] != 0u) {
            std::string rerr(resp_hdr[3], '\0');
            if (resp_hdr[3] > 0) recv_all_fd(fd, rerr.data(), resp_hdr[3]);
            ::close(fd);
            err = "vision encoder failed: " + rerr;
            return false;
        }
        const uint32_t nvis = resp_hdr[1];
        const uint32_t odim = resp_hdr[2];
        out.is_video = is_video;
        out.llm_t = pv.grid_t;
        out.llm_h = pv.grid_h / 2u;
        out.llm_w = pv.grid_w / 2u;
        out.n_vis = nvis;
        out.content_hash = pv.content_hash;
        out.pair_timestamps_s = pv.pair_timestamps_s;
        out.embeds_bf16.resize(static_cast<size_t>(nvis) * odim);
        if (!recv_all_fd(fd, out.embeds_bf16.data(), out.embeds_bf16.size() * sizeof(uint16_t))) {
            ::close(fd);
            err = "vision encoder IPC recv embeddings failed";
            return false;
        }
        ::close(fd);
        if (nvis != out.llm_t * out.llm_h * out.llm_w || odim != 2048u) {
            err = "vision encoder shape mismatch";
            return false;
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            if (lru.size() >= kCap) lru.erase(lru.begin());
            lru.push_back({key, out});
        }
        return true;
    }
};

struct ServerState {
    Qwen4Tokenizer tok;
    std::string sock_path;
    std::string served_model_name;
    std::string default_rsm = "block";
    int max_batch = 1;
    int max_ctx = 1048576;
    EngineMetrics metrics;
    PrioritySlotPool slots{1};
    VisionClient vision;
    std::atomic<uint64_t> req_counter{0};

    ServerState() = delete;
    ServerState(const std::string& sock, const std::string& model, const std::string& rsm, int mb, int mc)
        : sock_path(sock), served_model_name(model), default_rsm(rsm), max_batch(mb), max_ctx(mc), slots(mb) {
        metrics.model = model;
        metrics.max_batch = mb;
        vision.vis_sock_path = sock + ".vis";
    }
};

// ============================================================================
// Request parsing / normalization helpers
// ============================================================================
static bool jval_truthy(const JVal* v) {
    if (!v) return false;
    switch (v->type) {
        case JVal::NUL: return false;
        case JVal::BOOL: return v->b;
        case JVal::NUM: return v->num != 0.0;
        case JVal::STR: return !v->str.empty();
        case JVal::ARR: return !v->arr.empty();
        case JVal::INT_ARR: return !v->int_arr.empty();
        case JVal::OBJ: return !v->obj.empty();
    }
    return false;
}

static std::string jval_to_py_str(const JVal* v) {
    if (!v) return "None";
    switch (v->type) {
        case JVal::NUL: return "None";
        case JVal::BOOL: return v->b ? "True" : "False";
        case JVal::NUM: return v->num_raw.empty() ? std::to_string(v->num) : v->num_raw;
        case JVal::STR: return v->str;
        default: return json_dump_py(*v);
    }
}

static double jval_to_double(const JVal* v, double def) {
    if (!v || v->type == JVal::NUL) return def;
    if (v->type == JVal::NUM) return v->num;
    if (v->type == JVal::STR) {
        char* endp = nullptr;
        double d = std::strtod(v->str.c_str(), &endp);
        if (endp && endp != v->str.c_str()) return d;
    }
    if (v->type == JVal::BOOL) return v->b ? 1.0 : 0.0;
    return def;
}

static int64_t jval_to_int(const JVal* v, int64_t def) {
    if (!v || v->type == JVal::NUL) return def;
    if (v->type == JVal::NUM) {
        if (!v->num_raw.empty()) return (int64_t)std::strtoll(v->num_raw.c_str(), nullptr, 10);
        return (int64_t)v->num;
    }
    if (v->type == JVal::STR) {
        char* endp = nullptr;
        long long iv = std::strtoll(v->str.c_str(), &endp, 10);
        if (endp && endp != v->str.c_str()) return (int64_t)iv;
    }
    if (v->type == JVal::BOOL) return v->b ? 1 : 0;
    return def;
}

static std::string random_hex(size_t n) {
    static std::atomic<uint64_t> counter{0};
    std::string out;
    out.reserve(n);
    static const char* hex = "0123456789abcdef";
    while (out.size() < n) {
        uint64_t x = counter.fetch_add(0x9E3779B97F4A7C15ULL) ^
                     (uint64_t)std::chrono::high_resolution_clock::now().time_since_epoch().count() ^
                     ((uint64_t)::getpid() << 32);
        x += 0x9E3779B97F4A7C15ULL;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
        x = x ^ (x >> 31);
        for (int i = 0; i < 16 && out.size() < n; ++i) {
            out.push_back(hex[(x >> (4 * (15 - i))) & 0xF]);
        }
    }
    return out;
}

static int64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::system_clock::now().time_since_epoch()).count();
}

struct Sampling {
    float temp = 1.0f;
    float top_p = 0.95f;
    int32_t top_k = 20;
    uint64_t seed = 0;
    uint32_t rsm_mode = 0;
    float presence_penalty = 0.0f;
    float repetition_penalty = 1.0f;
    bool invalid_repetition_penalty = false;
};

static Sampling extract_sampling(const JVal& root, const std::string& default_rsm) {
    Sampling s;
    const JVal* temp_j = root.find("temperature");
    double temp = 1.0;
    if (temp_j && temp_j->type != JVal::NUL) temp = jval_to_double(temp_j, 1.0);
    s.temp = (float)temp;
    const JVal* top_p_j = root.find("top_p");
    const JVal* top_k_j = root.find("top_k");
    if (temp > 0.0) {
        s.top_p = (top_p_j && top_p_j->type != JVal::NUL) ? (float)jval_to_double(top_p_j, 0.95) : 0.95f;
        s.top_k = (top_k_j && top_k_j->type != JVal::NUL) ? (int32_t)jval_to_int(top_k_j, 20) : 20;
    } else {
        s.top_p = 1.0f;
        s.top_k = 0;
    }
    const JVal* seed_j = root.find("seed");
    if (seed_j && seed_j->type != JVal::NUL) {
        if (seed_j->type == JVal::NUM && !seed_j->num_raw.empty()) {
            s.seed = (uint64_t)std::strtoull(seed_j->num_raw.c_str(), nullptr, 10);
        } else {
            s.seed = (uint64_t)jval_to_int(seed_j, 0);
        }
    } else {
        s.seed = (uint64_t)now_ns() & 0xFFFFFFFFFFFFFFFFULL;
    }
    const JVal* rsm_j = root.find("rsm");
    std::string rsm_str = default_rsm;
    if (rsm_j && rsm_j->type != JVal::NUL) rsm_str = jval_to_py_str(rsm_j);
    rsm_str = lower_ascii(rsm_str);
    s.rsm_mode = (rsm_str == "standard") ? 1u : 0u;
    const JVal* pp_j = root.find("presence_penalty");
    s.presence_penalty = (pp_j && pp_j->type != JVal::NUL) ? (float)jval_to_double(pp_j, 0.0) : 0.0f;
    const JVal* rp_j = root.find("repetition_penalty");
    if (rp_j && rp_j->type != JVal::NUL) {
        if (rp_j->type == JVal::NUM && std::isfinite(rp_j->num) && rp_j->num > 0.0 && rp_j->num <= 10.0) {
            s.repetition_penalty = (float)rp_j->num;
        } else {
            s.invalid_repetition_penalty = true;
        }
    }
    return s;
}

static int64_t extract_max_tokens(const JVal& root, int64_t default_max) {
    const JVal* v = root.find("max_completion_tokens");
    if (!v || v->type == JVal::NUL) v = root.find("max_tokens");
    if (!v || v->type == JVal::NUL) return default_max;
    int64_t iv = jval_to_int(v, default_max);
    return iv > 0 ? iv : default_max;
}

static bool explicit_zero_max_tokens(const JVal& root) {
    for (const char* key : {"max_tokens", "max_completion_tokens"}) {
        const JVal* v = root.find(key);
        if (v && v->type != JVal::NUL) {
            if (v->type == JVal::NUM) {
                int64_t iv = jval_to_int(v, 1);
                if (iv == 0) return true;
            } else if (v->type == JVal::STR) {
                char* endp = nullptr;
                long long iv = std::strtoll(v->str.c_str(), &endp, 10);
                if (endp && endp != v->str.c_str() && iv == 0) return true;
            } else if (v->type == JVal::BOOL) {
                if (!v->b) return true;
            }
            return false;
        }
    }
    return false;
}

static uint64_t hash_cache_salt(const JVal& root) {
    const JVal* cs = root.find("cache_salt");
    if (!cs || cs->type == JVal::NUL) return 0;
    std::string cs_s = jval_to_py_str(cs);
    if (cs_s.empty()) return 0;
    uint8_t digest[8];
    blake2b(cs_s.data(), cs_s.size(), digest, 8);
    uint64_t v = 0;
    for (int i = 7; i >= 0; --i) v = (v << 8) | digest[i];
    return v | 1ULL;
}

// Text of a content-block array, preferring cache_control:{type:"ephemeral"} blocks.
static void salt_blocks(const JVal& arr, std::vector<std::string>& parts) {
    std::vector<std::string> cc;
    bool any_cc = false;
    for (const auto& b : arr.arr) {
        if (b.type != JVal::OBJ) continue;
        const JVal* ty = b.find("type");
        const JVal* txt = b.find("text");
        const JVal* cctl = b.find("cache_control");
        bool ephemeral = ty && ty->type == JVal::STR && ty->str == "text" &&
                         cctl && cctl->type == JVal::OBJ;
        if (ephemeral) {
            const JVal* cct = cctl->find("type");
            ephemeral = cct && cct->type == JVal::STR && cct->str == "ephemeral";
        }
        if (ephemeral && txt && txt->type == JVal::STR && !txt->str.empty()) {
            cc.push_back(txt->str);
            any_cc = true;
        }
    }
    if (any_cc) {
        for (const auto& s : cc) if (!s.empty()) parts.push_back(s);
        return;
    }
    for (const auto& b : arr.arr) {
        if (b.type != JVal::OBJ) continue;
        const JVal* txt = b.find("text");
        if (txt && txt->type == JVal::STR && !txt->str.empty()) parts.push_back(txt->str);
    }
}

// System/developer message text for chat-completions-style requests.
static void system_text_from_messages(const JVal& msgs_arr, std::vector<std::string>& parts) {
    for (const auto& m : msgs_arr.arr) {
        if (m.type != JVal::OBJ) continue;
        const JVal* role = m.find("role");
        if (!role || role->type != JVal::STR) continue;
        if (role->str != "system" && role->str != "developer") continue;
        const JVal* content = m.find("content");
        if (!content || content->type == JVal::NUL) continue;
        if (content->type == JVal::STR) {
            if (!content->str.empty()) parts.push_back(content->str);
        } else if (content->type == JVal::ARR) {
            salt_blocks(*content, parts);
        }
    }
}

// Server-side cache-salt derivation for clients that never send one (opt-in via
// ALDRISE_CACHE_SALT_NS=1; mirrors the server_ipc.py fallback chain). OpenClaude
// sends metadata.user_id = JSON {device_id, account_uuid, session_id} on every
// main request; hashing it namespaces the engine prefix cache per conversation
// and stays stable across turns even if the system prompt is edited mid-session.
// Fallback chain: metadata.user_id -> cache_control-marked system blocks ->
// system field -> system/developer messages -> 0 (historical single namespace).
static uint64_t derive_cache_salt(const JVal& root) {
    const JVal* meta = root.find("metadata");
    if (meta && meta->type == JVal::OBJ) {
        const JVal* uid = meta->find("user_id");
        if (uid && uid->type != JVal::NUL) {
            std::string blob = jval_to_py_str(uid);
            if (!blob.empty()) {
                uint8_t digest[8];
                blake2b(blob.data(), blob.size(), digest, 8);
                uint64_t v = 0;
                for (int i = 7; i >= 0; --i) v = (v << 8) | digest[i];
                return v | 1ULL;
            }
        }
    }
    std::vector<std::string> parts;
    const JVal* sys = root.find("system");
    if (sys && sys->type != JVal::NUL) {
        if (sys->type == JVal::STR) {
            if (!sys->str.empty()) parts.push_back(sys->str);
        } else if (sys->type == JVal::ARR) {
            salt_blocks(*sys, parts);
        }
    }
    if (parts.empty()) {
        const JVal* msgs = root.find("messages");
        if (msgs && msgs->type == JVal::ARR) system_text_from_messages(*msgs, parts);
    }
    if (parts.empty()) return 0;
    std::string blob;
    for (size_t i = 0; i < parts.size(); ++i) {
        if (i) blob += "\n\n";
        blob += parts[i];
    }
    uint8_t digest[8];
    blake2b(blob.data(), blob.size(), digest, 8);
    uint64_t v = 0;
    for (int i = 7; i >= 0; --i) v = (v << 8) | digest[i];
    return v | 1ULL;
}

// Opt-in per-conversation cache namespacing for clients that never send a
// cache_salt. ALDRISE_CACHE_SALT_NS=1 enables it; the default keeps the
// historical single salt=0 namespace so multi-agent setups keep sharing the
// base prompt's KV across sessions. An explicit client salt (including an
// empty string) wins and keeps its historical meaning.
static uint64_t effective_cache_salt(const JVal& root) {
    const JVal* cs = root.find("cache_salt");
    if (cs && cs->type != JVal::NUL) return hash_cache_salt(root);
    if (std::getenv("ALDRISE_CACHE_SALT_NS") &&
        std::string(std::getenv("ALDRISE_CACHE_SALT_NS")) == "1") {
        return derive_cache_salt(root);
    }
    return 0;
}

struct MediaInput {
    bool is_video = false;
    std::string src;
    std::vector<std::string> video_frames;
    float fps = 2.0f;
};

static bool extract_media_part(const JVal& p, MediaInput& out) {
    if (p.type != JVal::OBJ) return false;
    const JVal* ty = p.find("type");
    if (!ty || ty->type != JVal::STR) return false;
    out = MediaInput{};
    if (ty->str == "image_url") {
        const JVal* iu = p.find("image_url");
        if (iu && iu->type == JVal::OBJ) {
            const JVal* u = iu->find("url");
            if (u && u->type == JVal::STR && !u->str.empty()) { out.src = u->str; return true; }
        }
        if (iu && iu->type == JVal::STR && !iu->str.empty()) { out.src = iu->str; return true; }
    } else if (ty->str == "image") {
        const JVal* im = p.find("image");
        if (im && im->type == JVal::STR && !im->str.empty()) { out.src = im->str; return true; }
        const JVal* u = p.find("url");
        if (u && u->type == JVal::STR && !u->str.empty()) { out.src = u->str; return true; }
        const JVal* pa = p.find("path");
        if (pa && pa->type == JVal::STR && !pa->str.empty()) { out.src = pa->str; return true; }
        const JVal* b64 = p.find("base64");
        if (b64 && b64->type == JVal::STR && !b64->str.empty()) { out.src = b64->str; return true; }
        const JVal* src = p.find("source");
        if (src && src->type == JVal::OBJ) {
            const JVal* st = src->find("type");
            if (st && st->type == JVal::STR) {
                if (st->str == "base64") {
                    const JVal* d = src->find("data");
                    if (d && d->type == JVal::STR && !d->str.empty()) {
                        const JVal* mt = src->find("media_type");
                        std::string mime = (mt && mt->type == JVal::STR && !mt->str.empty()) ? mt->str : "image/png";
                        out.src = "data:" + mime + ";base64," + d->str;
                        return true;
                    }
                } else if (st->str == "url") {
                    const JVal* su = src->find("url");
                    if (su && su->type == JVal::STR && !su->str.empty()) { out.src = su->str; return true; }
                }
            }
        }
    } else if (ty->str == "video_url" || ty->str == "video") {
        out.is_video = true;
        const JVal* fps_j = p.find("fps");
        if (fps_j && fps_j->type == JVal::NUM && fps_j->num > 0.0) out.fps = static_cast<float>(fps_j->num);
        if (ty->str == "video_url") {
            const JVal* vu = p.find("video_url");
            if (vu && vu->type == JVal::OBJ) {
                const JVal* u = vu->find("url");
                if (u && u->type == JVal::STR && !u->str.empty()) { out.src = u->str; return true; }
                const JVal* vf = vu->find("fps");
                if (vf && vf->type == JVal::NUM && vf->num > 0.0) out.fps = static_cast<float>(vf->num);
            }
            if (vu && vu->type == JVal::STR && !vu->str.empty()) { out.src = vu->str; return true; }
        }
        const JVal* v = p.find("video");
        if (v && v->type == JVal::STR && !v->str.empty()) { out.src = v->str; return true; }
        if (v && v->type == JVal::ARR && !v->arr.empty()) {
            for (const auto& item : v->arr) {
                if (item.type == JVal::STR && !item.str.empty()) out.video_frames.push_back(item.str);
                else if (item.type == JVal::OBJ) {
                    const JVal* u = item.find("url");
                    if (u && u->type == JVal::STR && !u->str.empty()) out.video_frames.push_back(u->str);
                }
            }
            if (!out.video_frames.empty()) return true;
        }
        const JVal* u = p.find("url");
        if (u && u->type == JVal::STR && !u->str.empty()) { out.src = u->str; return true; }
        const JVal* pa = p.find("path");
        if (pa && pa->type == JVal::STR && !pa->str.empty()) { out.src = pa->str; return true; }
    }
    return false;
}

static std::string reasoning_to_text(const JVal* r) {
    if (!r || r->type == JVal::NUL) return "";
    if (r->type == JVal::STR) return r->str;
    if (r->type == JVal::ARR) {
        std::string out;
        for (const auto& part : r->arr) {
            if (part.type == JVal::STR) out += part.str;
            else if (part.type == JVal::OBJ) {
                const JVal* ty = part.find("type");
                if (!ty || ty->type == JVal::NUL || (ty->type == JVal::STR && ty->str == "text")) {
                    const JVal* t = part.find("text");
                    if (t && t->type == JVal::STR) out += t->str;
                } else {
                    out += json_dump_py(part);
                }
            } else {
                out += json_dump_py(part);
            }
        }
        return out;
    }
    return json_dump_py(*r);
}

static void normalize_messages(const JVal* msgs_j,
                               std::vector<ChatMessage>& out,
                               std::vector<MediaInput>& media_out,
                               std::string& err) {
    out.clear();
    media_out.clear();
    (void)err;
    if (!msgs_j || msgs_j->type != JVal::ARR) return;
    for (const auto& m : msgs_j->arr) {
        if (m.type != JVal::OBJ) continue;
        ChatMessage cm;
        const JVal* role_j = m.find("role");
        cm.role = (role_j && role_j->type == JVal::STR) ? role_j->str : "";
        const JVal* cj = m.find("content");
        std::vector<ChatContentPart> promoted_tool_media;
        if (!cj || cj->type == JVal::NUL) {
            cm.content = "";
        } else if (cj->type == JVal::STR) {
            cm.content = cj->str;
        } else if (cj->type == JVal::ARR) {
            bool any_mm = false;
            MediaInput tmp_mi;
            for (const auto& part : cj->arr) {
                if (part.type == JVal::OBJ && extract_media_part(part, tmp_mi)) { any_mm = true; break; }
            }
            if (any_mm) {
                std::string tool_txt;
                for (const auto& part : cj->arr) {
                    if (part.type == JVal::OBJ) {
                        MediaInput mi;
                        if (extract_media_part(part, mi)) {
                            ChatContentPart cp;
                            cp.kind = mi.is_video ? ChatContentPart::VIDEO : ChatContentPart::IMAGE;
                            media_out.push_back(std::move(mi));
                            if (cm.role == "tool") promoted_tool_media.push_back(std::move(cp));
                            else cm.parts.push_back(std::move(cp));
                        } else {
                            const JVal* ty = part.find("type");
                            if (ty && ty->type == JVal::STR && ty->str == "text") {
                                const JVal* t = part.find("text");
                                std::string ts;
                                if (t && t->type == JVal::STR) ts = t->str;
                                else if (t && t->type != JVal::NUL) ts = jval_to_py_str(t);
                                if (cm.role == "tool") tool_txt += ts;
                                else cm.parts.push_back({ChatContentPart::TEXT, std::move(ts)});
                            }
                        }
                    } else if (part.type == JVal::STR) {
                        if (cm.role == "tool") tool_txt += part.str;
                        else cm.parts.push_back({ChatContentPart::TEXT, part.str});
                    }
                }
                cm.content = tool_txt;
            } else {
                std::string joined;
                for (const auto& part : cj->arr) {
                    if (part.type == JVal::OBJ) {
                        const JVal* ty = part.find("type");
                        if (ty && ty->type == JVal::STR && ty->str == "text") {
                            const JVal* t = part.find("text");
                            if (t && t->type == JVal::STR) joined += t->str;
                            else if (t && t->type != JVal::NUL) joined += jval_to_py_str(t);
                        }
                    } else if (part.type == JVal::STR) {
                        joined += part.str;
                    }
                }
                cm.content = joined;
            }
        } else {
            cm.content = json_dump_py(*cj);
        }
        // reasoning bridging
        const JVal* rc = m.find("reasoning_content");
        if (rc) {
            cm.has_reasoning_content = true;
            cm.reasoning_content = reasoning_to_text(rc);
        } else {
            const JVal* rj = m.find("reasoning");
            if (rj && rj->type == JVal::STR) {
                cm.has_reasoning_content = true;
                cm.reasoning_content = rj->str;
            }
        }
        // tool calls
        const JVal* tcs = m.find("tool_calls");
        if (tcs && tcs->type == JVal::ARR) {
            for (const auto& tc : tcs->arr) {
                if (tc.type != JVal::OBJ) continue;
                ChatToolCall cc;
                const JVal* id_j = tc.find("id");
                if (id_j && id_j->type == JVal::STR) cc.id = id_j->str;
                else if (id_j && id_j->type != JVal::NUL) cc.id = jval_to_py_str(id_j);
                const JVal* fn = tc.find("function");
                const JVal* args = nullptr;
                if (fn && fn->type == JVal::OBJ) {
                    const JVal* nm = fn->find("name");
                    cc.name = (nm && nm->type == JVal::STR) ? nm->str : (nm && nm->type != JVal::NUL ? jval_to_py_str(nm) : std::string());
                    args = fn->find("arguments");
                } else {
                    const JVal* nm = tc.find("name");
                    cc.name = (nm && nm->type == JVal::STR) ? nm->str : (nm && nm->type != JVal::NUL ? jval_to_py_str(nm) : std::string());
                    args = tc.find("arguments");
                }
                cc.arguments.type = JVal::OBJ;
                if (args) {
                    if (args->type == JVal::STR) {
                        std::string s = trim_ascii(args->str);
                        if (!s.empty()) {
                            JVal parsed;
                            JsonParser jp(s.data(), s.size());
                            if (jp.parse(parsed) && parsed.type == JVal::OBJ) cc.arguments = std::move(parsed);
                        }
                    } else if (args->type == JVal::OBJ) {
                        cc.arguments = *args;
                    }
                }
                cm.tool_calls.push_back(std::move(cc));
            }
        }
        const JVal* tcid = m.find("tool_call_id");
        if (tcid && tcid->type == JVal::STR) cm.tool_call_id = tcid->str;
        out.push_back(std::move(cm));
        if (!promoted_tool_media.empty()) {
            ChatMessage um;
            um.role = "user";
            um.parts = std::move(promoted_tool_media);
            out.push_back(std::move(um));
        }
    }

    // GitHub Issue #6: clamp pre-poisoned multi-turn histories.
    int last_user_idx = -1;
    for (size_t i = 0; i < out.size(); ++i) if (out[i].role == "user") last_user_idx = (int)i;
    for (int i = 0; i < last_user_idx; ++i) {
        if (out[(size_t)i].role == "assistant" && out[(size_t)i].has_reasoning_content) {
            std::string tail = rstrip_ws(out[(size_t)i].reasoning_content);
            if (!tail.empty()) {
                char c = tail.back();
                if (c != '.' && c != '?' && c != '!' && c != '\n') {
                    out[(size_t)i].reasoning_content = tail + " (thinking concluded.)";
                }
            }
        }
    }
    (void)err;
}

static bool is_title_gen_request(const std::vector<ChatMessage>& messages, bool has_tools) {
    if (has_tools || messages.empty() || messages.size() > 3) return false;
    size_t total_chars = 0;
    for (const auto& m : messages) total_chars += m.content.size();
    if (total_chars > 4000) return false;
    std::string sys_txt;
    for (const auto& m : messages) {
        if (m.role == "system") {
            if (!sys_txt.empty()) sys_txt += " ";
            sys_txt += m.content;
        }
    }
    sys_txt = lower_ascii(sys_txt);
    if (sys_txt.empty()) return false;
    if (sys_txt.find("title generator") != std::string::npos) return true;
    if (sys_txt.find("title") != std::string::npos) {
        static const char* kws[] = {
            "50 characters", "concise title", "short title", "brief title", "session title",
            "conversation title", "generate a title", "generate a brief", "generate a short",
            "title for this", "title for the", "summarize", "no quotes", "one line"
        };
        for (const char* kw : kws) {
            if (sys_txt.find(kw) != std::string::npos) return true;
        }
    }
    return false;
}

static std::string build_usage_json(size_t plen, size_t glen, const IpcStats& st) {
    int cached = st.prefix_hits;
    std::string s = "{\"prompt_tokens\":" + std::to_string(plen) +
                    ",\"completion_tokens\":" + std::to_string(glen) +
                    ",\"total_tokens\":" + std::to_string(plen + glen) +
                    ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(cached) + "}" +
                    ",\"draft_steps\":" + std::to_string(st.draft_steps) +
                    ",\"draft_tokens\":" + std::to_string(st.draft_tokens) +
                    ",\"accepted_tokens\":" + std::to_string(st.accepted_tokens) +
                    ",\"prefix_cache_hits\":" + std::to_string(cached) + "}";
    return s;
}

static bool is_eos_stop_set(const Qwen4Tokenizer& tok, int32_t id) {
    return id == tok.id_eos || id == 248044 || id == 248046;
}

static std::string strip_leading_newlines(const std::string& s) {
    size_t i = 0;
    while (i < s.size() && s[i] == '\n') ++i;
    return s.substr(i);
}
static std::string strip_newlines_both(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && s[a] == '\n') ++a;
    while (b > a && s[b - 1] == '\n') --b;
    return s.substr(a, b - a);
}

static void split_qwen3_reasoning(const Qwen4Tokenizer& tok,
                                  const std::vector<int32_t>& gen_ids,
                                  bool prompt_ends_with_think,
                                  bool preserve_tool_tags,
                                  bool& saw_think,
                                  std::string& r_txt,
                                  std::string& c_txt) {
    bool in_think = prompt_ends_with_think;
    bool in_tc = false;
    saw_think = prompt_ends_with_think;
    std::vector<int32_t> r_ids, c_ids;
    for (int32_t tid : gen_ids) {
        if (in_tc) {
            c_ids.push_back(tid);
            if (tid == tok.id_tool_call_end) in_tc = false;
            continue;
        }
        if (tid == tok.id_think_start) { in_think = true; saw_think = true; continue; }
        if (tid == tok.id_think_end) { in_think = false; continue; }
        if (preserve_tool_tags && tid == tok.id_tool_call_start) {
            in_think = false;
            in_tc = true;
            c_ids.push_back(tid);
            continue;
        }
        if (in_think) r_ids.push_back(tid);
        else c_ids.push_back(tid);
    }
    r_txt = saw_think ? strip_newlines_both(tok.decode(r_ids, true)) : std::string();
    if (!preserve_tool_tags) {
        c_txt = tok.decode(c_ids, true);
    } else {
        std::vector<int32_t> filtered;
        filtered.reserve(c_ids.size());
        for (int32_t t : c_ids) {
            if (t == tok.id_eos || t == 248044 || t == 248046) continue;
            filtered.push_back(t);
        }
        c_txt = tok.decode(filtered, false);
    }
    if (saw_think) c_txt = strip_leading_newlines(c_txt);
}

// ---- minimal OpenAI tool-call parsing (Qwen XML + Hermes JSON fallback) ----
static void resolve_schema_types(const JVal* schema, std::set<std::string>& out) {
    if (!schema || schema->type != JVal::OBJ) return;
    const JVal* t = schema->find("type");
    if (t) {
        if (t->type == JVal::STR && !t->str.empty()) out.insert(t->str);
        else if (t->type == JVal::ARR) {
            for (const auto& x : t->arr) if (x.type == JVal::STR) out.insert(x.str);
        }
    }
    for (const char* k : {"anyOf", "oneOf", "allOf"}) {
        const JVal* subs = schema->find(k);
        if (subs && subs->type == JVal::ARR) {
            for (const auto& sub : subs->arr) resolve_schema_types(&sub, out);
        }
    }
}

static JVal coerce_param_value(const std::string& raw_val, const JVal* prop_schema) {
    std::string val_s = raw_val;
    while (!val_s.empty() && (val_s.front() == '\r' || val_s.front() == '\n')) val_s.erase(val_s.begin());
    while (!val_s.empty() && (val_s.back() == '\r' || val_s.back() == '\n')) val_s.pop_back();
    std::set<std::string> types;
    resolve_schema_types(prop_schema, types);
    types.erase("null");
    auto make_str = [&](const std::string& s) { JVal v; v.type = JVal::STR; v.str = s; return v; };
    auto try_json = [&](const std::string& s, JVal& out) -> bool {
        JsonParser jp(s.data(), s.size());
        return jp.parse(out);
    };
    if (types.count("string") && types.size() == 1) return make_str(val_s);
    if (types.count("integer") && !types.count("string")) {
        std::string st = trim_ascii(val_s);
        char* endp = nullptr;
        long long iv = std::strtoll(st.c_str(), &endp, 10);
        if (endp && endp != st.c_str() && *endp == '\0') {
            JVal v; v.type = JVal::NUM; v.num = (double)iv; v.num_raw = std::to_string(iv); return v;
        }
        if (!types.count("number")) return make_str(val_s);
    }
    if (types.count("number") && !types.count("string")) {
        std::string st = trim_ascii(val_s);
        char* endp = nullptr;
        double d = std::strtod(st.c_str(), &endp);
        if (endp && endp != st.c_str() && *endp == '\0') {
            JVal v; v.type = JVal::NUM; v.num = d; v.num_raw = st; return v;
        }
        return make_str(val_s);
    }
    if (types.count("boolean") && !types.count("string")) {
        std::string low = lower_ascii(trim_ascii(val_s));
        if (low == "true") { JVal v; v.type = JVal::BOOL; v.b = true; return v; }
        if (low == "false") { JVal v; v.type = JVal::BOOL; v.b = false; return v; }
        return make_str(val_s);
    }
    if ((types.count("object") || types.count("array")) && !types.count("string")) {
        std::string st = trim_ascii(val_s);
        JVal parsed;
        if (try_json(st, parsed)) return parsed;
        return make_str(val_s);
    }
    if (types.count("string")) {
        std::string st = trim_ascii(val_s);
        if (types.count("boolean")) {
            std::string low = lower_ascii(st);
            if (low == "true") { JVal v; v.type = JVal::BOOL; v.b = true; return v; }
            if (low == "false") { JVal v; v.type = JVal::BOOL; v.b = false; return v; }
        }
        if (types.count("integer")) {
            char* endp = nullptr;
            long long iv = std::strtoll(st.c_str(), &endp, 10);
            if (endp && endp != st.c_str() && *endp == '\0') {
                JVal v; v.type = JVal::NUM; v.num = (double)iv; v.num_raw = std::to_string(iv); return v;
            }
        }
        if (types.count("number")) {
            char* endp = nullptr;
            double d = std::strtod(st.c_str(), &endp);
            if (endp && endp != st.c_str() && *endp == '\0') {
                JVal v; v.type = JVal::NUM; v.num = d; v.num_raw = st; return v;
            }
        }
        if ((types.count("object") && !st.empty() && st.front() == '{' && st.back() == '}') ||
            (types.count("array") && !st.empty() && st.front() == '[' && st.back() == ']')) {
            JVal parsed;
            if (try_json(st, parsed)) return parsed;
        }
        return make_str(val_s);
    }
    std::string st = trim_ascii(val_s);
    if (st == "true" || st == "false" || st == "null" ||
        (!st.empty() && ((st.front() == '{' && st.back() == '}') || (st.front() == '[' && st.back() == ']')))) {
        JVal parsed;
        if (try_json(st, parsed)) return parsed;
    }
    return make_str(val_s);
}

struct ParsedToolCallOut {
    std::string id;
    std::string name;
    std::string arguments_json;
};

static bool env_flag_default_true(const char* name) {
    const char* v = std::getenv(name);
    if (!v || !*v) return true;
    std::string s = lower_ascii(trim_ascii(v));
    return !(s == "0" || s == "false" || s == "no" || s == "off");
}

static int env_int_default(const char* name, int def) {
    const char* v = std::getenv(name);
    if (!v || !*v) return def;
    char* endp = nullptr;
    long lv = std::strtol(v, &endp, 10);
    if (!endp || endp == v || lv < 0 || lv > 1000000) return def;
    return (int)lv;
}

static bool q4_bare_json_tool_fallback_enabled() {
    return env_flag_default_true("Q4_BARE_JSON_TOOL_FALLBACK");
}

static std::string canonicalize_json_val(const JVal& v) {
    switch (v.type) {
        case JVal::NUL: return "null";
        case JVal::BOOL: return v.b ? "true" : "false";
        case JVal::NUM: {
            if (!v.num_raw.empty()) {
                if (v.num_raw.find('.') == std::string::npos &&
                    v.num_raw.find('e') == std::string::npos &&
                    v.num_raw.find('E') == std::string::npos) return v.num_raw;
            }
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%.17g", v.num);
            return std::string(buf);
        }
        case JVal::STR: return "\"" + json_escape(v.str) + "\"";
        case JVal::ARR: {
            std::string out = "[";
            for (size_t i = 0; i < v.arr.size(); ++i) {
                if (i) out += ",";
                out += canonicalize_json_val(v.arr[i]);
            }
            out += "]";
            return out;
        }
        case JVal::INT_ARR: {
            std::string out = "[";
            for (size_t i = 0; i < v.int_arr.size(); ++i) {
                if (i) out += ",";
                out += std::to_string(v.int_arr[i]);
            }
            out += "]";
            return out;
        }
        case JVal::OBJ: {
            std::vector<size_t> order(v.obj.size());
            for (size_t i = 0; i < order.size(); ++i) order[i] = i;
            std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                return v.obj[a].first < v.obj[b].first;
            });
            std::string out = "{";
            for (size_t i = 0; i < order.size(); ++i) {
                if (i) out += ",";
                const auto& kv = v.obj[order[i]];
                out += "\"" + json_escape(kv.first) + "\":" + canonicalize_json_val(kv.second);
            }
            out += "}";
            return out;
        }
    }
    return "null";
}

static std::string canonicalize_json_str(const std::string& raw) {
    std::string trimmed = trim_ws(raw);
    if (trimmed.empty()) return "{}";
    JVal v;
    JsonParser jp(trimmed.data(), trimmed.size());
    if (jp.parse(v)) return canonicalize_json_val(v);
    return trimmed;
}

static std::string canonical_history_tc_sig(const std::vector<ChatToolCall>& calls) {
    std::string sig;
    for (size_t i = 0; i < calls.size(); ++i) {
        if (i) sig += "\n";
        sig += calls[i].name + "\t" + canonicalize_json_val(calls[i].arguments);
    }
    return sig;
}

static std::string canonical_parsed_tc_sig(const std::vector<ParsedToolCallOut>& calls) {
    std::string sig;
    for (size_t i = 0; i < calls.size(); ++i) {
        if (i) sig += "\n";
        sig += calls[i].name + "\t" + canonicalize_json_str(calls[i].arguments_json);
    }
    return sig;
}

static std::string truncate_snippet_utf8(const std::string& raw, size_t max_bytes = 320) {
    std::string s = trim_ws(raw);
    for (char& c : s) {
        if (c == '\r' || c == '\n' || c == '\t') c = ' ';
    }
    if (s.size() <= max_bytes) return s;
    size_t cut = max_bytes;
    while (cut > 0 && ((unsigned char)s[cut] & 0xC0) == 0x80) --cut;
    if (cut == 0) cut = max_bytes;
    return s.substr(0, cut) + "...";
}

struct ToolLoopAnalysis {
    int trailing_dup_count = 0;
    std::string last_tc_sig;
    std::string last_tool_name;
    std::string last_tool_snippet;
};

static ToolLoopAnalysis analyze_trailing_tool_loop(const std::vector<ChatMessage>& msgs) {
    ToolLoopAnalysis res;
    int i = (int)msgs.size() - 1;
    bool saw_trailing_tool = false;
    while (i >= 0 && (msgs[i].role == "tool" || msgs[i].role == "system")) {
        if (msgs[i].role == "tool") {
            saw_trailing_tool = true;
            if (res.last_tool_snippet.empty() && !msgs[i].content.empty()) {
                res.last_tool_snippet = truncate_snippet_utf8(msgs[i].content, 320);
            }
        }
        --i;
    }
    if (!saw_trailing_tool || i < 0 || msgs[i].role != "assistant" || msgs[i].tool_calls.empty()) {
        return res;
    }
    res.last_tc_sig = canonical_history_tc_sig(msgs[i].tool_calls);
    res.last_tool_name = msgs[i].tool_calls[0].name;
    res.trailing_dup_count = 1;
    --i;
    while (i >= 0) {
        while (i >= 0 && (msgs[i].role == "tool" || msgs[i].role == "system")) --i;
        if (i < 0 || msgs[i].role != "assistant" || msgs[i].tool_calls.empty()) break;
        if (canonical_history_tc_sig(msgs[i].tool_calls) != res.last_tc_sig) break;
        ++res.trailing_dup_count;
        --i;
    }
    return res;
}

static bool try_parse_bare_json_tool_calls(const std::string& content_raw,
                                           const JVal* tools,
                                           std::vector<ParsedToolCallOut>& out_calls) {
    out_calls.clear();
    if (!tools || tools->type != JVal::ARR || tools->arr.empty()) return false;
    std::unordered_set<std::string> declared_tools;
    for (const auto& t : tools->arr) {
        if (t.type != JVal::OBJ) continue;
        const JVal* fn = t.find("function");
        const JVal* nm = (fn && fn->type == JVal::OBJ) ? fn->find("name") : t.find("name");
        if (nm && nm->type == JVal::STR && !nm->str.empty()) declared_tools.insert(nm->str);
    }
    if (declared_tools.empty()) return false;

    std::string s = trim_ws(content_raw);
    if (s.rfind("```", 0) == 0) {
        size_t nl = s.find('\n');
        if (nl == std::string::npos || nl + 3 > s.size()) return false;
        std::string hdr = lower_ascii(trim_ws(s.substr(3, nl - 3)));
        if (!hdr.empty() && hdr != "json") return false;
        if (s.size() < nl + 4 || s.compare(s.size() - 3, 3, "```") != 0) return false;
        std::string inner = s.substr(nl + 1, s.size() - (nl + 1) - 3);
        if (inner.find("```") != std::string::npos) return false;
        s = trim_ws(inner);
    }
    if (s.empty() || (s[0] != '{' && s[0] != '[')) return false;

    JVal root;
    JsonParser jp(s.data(), s.size());
    if (!jp.parse(root)) return false;

    std::vector<const JVal*> items;
    if (root.type == JVal::OBJ) {
        items.push_back(&root);
    } else if (root.type == JVal::ARR && !root.arr.empty()) {
        for (const auto& el : root.arr) items.push_back(&el);
    } else {
        return false;
    }

    std::vector<ParsedToolCallOut> parsed;
    parsed.reserve(items.size());
    for (const JVal* it : items) {
        if (!it || it->type != JVal::OBJ) return false;
        const JVal* fn_obj = it;
        const JVal* f_nested = it->find("function");
        const JVal* t_fld = it->find("type");
        if (f_nested && f_nested->type == JVal::OBJ) {
            if (t_fld && (t_fld->type != JVal::STR || t_fld->str != "function")) return false;
            for (const auto& kv : it->obj) {
                if (kv.first != "id" && kv.first != "type" && kv.first != "function") return false;
            }
            fn_obj = f_nested;
        } else {
            for (const auto& kv : it->obj) {
                if (kv.first != "name" && kv.first != "arguments" &&
                    kv.first != "parameters" && kv.first != "id" && kv.first != "type") {
                    return false;
                }
            }
        }

        const JVal* nm = fn_obj->find("name");
        if (!nm || nm->type != JVal::STR || declared_tools.find(nm->str) == declared_tools.end()) {
            return false;
        }
        const JVal* ra = fn_obj->find("arguments");
        if (!ra) ra = fn_obj->find("parameters");

        std::string args_json = "{}";
        if (ra && ra->type != JVal::NUL) {
            if (ra->type == JVal::OBJ) {
                args_json = json_dump_py(*ra);
            } else if (ra->type == JVal::STR) {
                std::string astr = trim_ws(ra->str);
                JVal aobj;
                JsonParser ajp(astr.data(), astr.size());
                if (!ajp.parse(aobj) || aobj.type != JVal::OBJ) return false;
                args_json = json_dump_py(aobj);
            } else {
                return false;
            }
        }

        ParsedToolCallOut o;
        const JVal* id_j = it->find("id");
        o.id = (id_j && id_j->type == JVal::STR && !id_j->str.empty()) ? id_j->str : ("call_" + random_hex(12));
        o.name = nm->str;
        o.arguments_json = std::move(args_json);
        parsed.push_back(std::move(o));
    }

    if (parsed.empty()) return false;
    out_calls = std::move(parsed);
    return true;
}

static void parse_tool_calls_output(const std::string& content_raw,
                                    const JVal* tools,
                                    std::string& cleaned,
                                    bool& content_is_null,
                                    std::vector<ParsedToolCallOut>& out_calls,
                                    bool allow_bare_json = false) {
    out_calls.clear();
    content_is_null = false;
    // Build schema map name -> properties schema object
    std::unordered_map<std::string, const JVal*> schema_props;
    if (tools && tools->type == JVal::ARR) {
        for (const auto& t : tools->arr) {
            if (t.type != JVal::OBJ) continue;
            const JVal* fn = t.find("function");
            if (!fn || fn->type != JVal::OBJ) continue;
            const JVal* nm = fn->find("name");
            if (!nm || nm->type != JVal::STR) continue;
            const JVal* pars = fn->find("parameters");
            const JVal* props = (pars && pars->type == JVal::OBJ) ? pars->find("properties") : nullptr;
            schema_props[nm->str] = props;
        }
    }
    size_t pos = 0;
    std::string cleaned_acc;
    bool found_any = false;
    while (true) {
        size_t a = content_raw.find("<tool_call>", pos);
        if (a == std::string::npos) break;
        size_t b = content_raw.find("</tool_call>", a + 11);
        if (b == std::string::npos) {
            // Unclosed fallback: <tool_call>\s*(<function=... </function>)
            size_t fa = content_raw.find("<function=", a + 11);
            size_t fb = (fa == std::string::npos) ? std::string::npos : content_raw.find("</function>", fa);
            if (fa == std::string::npos || fb == std::string::npos) break;
            size_t end_blk = fb + 11;
            std::string inner = content_raw.substr(fa, end_blk - fa);
            // fall through with block boundaries a..end_blk
            b = end_blk;
            cleaned_acc += content_raw.substr(pos, a - pos);
            // parse XML inner directly below
            std::string body = inner;
            size_t fp = body.find("<function=");
            if (fp == std::string::npos) { pos = end_blk; continue; }
            size_t gt = body.find('>', fp);
            if (gt == std::string::npos) { pos = end_blk; continue; }
            std::string fname = trim_ascii(body.substr(fp + 10, gt - (fp + 10)));
            size_t fend = body.find("</function>", gt);
            std::string fbody = body.substr(gt + 1, fend == std::string::npos ? std::string::npos : fend - (gt + 1));
            JVal args; args.type = JVal::OBJ;
            const JVal* props = nullptr;
            auto it = schema_props.find(fname);
            if (it != schema_props.end()) props = it->second;
            size_t ppos = 0;
            while (true) {
                size_t pa = fbody.find("<parameter=", ppos);
                if (pa == std::string::npos) break;
                size_t pgt = fbody.find('>', pa + 11);
                if (pgt == std::string::npos) break;
                std::string pname = trim_ascii(fbody.substr(pa + 11, pgt - (pa + 11)));
                size_t pclose = fbody.find("</parameter>", pgt + 1);
                if (pclose == std::string::npos) break;
                std::string pval = trim_ws(fbody.substr(pgt + 1, pclose - (pgt + 1)));
                const JVal* pschema = (props && props->type == JVal::OBJ) ? props->find(pname.c_str()) : nullptr;
                args.obj.emplace_back(pname, coerce_param_value(pval, pschema));
                ppos = pclose + 12;
            }
            ParsedToolCallOut o;
            o.id = "call_" + random_hex(12);
            o.name = fname;
            o.arguments_json = json_dump_py(args);
            out_calls.push_back(o);
            found_any = true;
            pos = end_blk;
            continue;
        }
        cleaned_acc += content_raw.substr(pos, a - pos);
        std::string inner = trim_ws(content_raw.substr(a + 11, b - (a + 11)));
        pos = b + 12;
        // XML style
        size_t fp = inner.find("<function=");
        bool parsed = false;
        if (fp != std::string::npos) {
            size_t gt = inner.find('>', fp);
            if (gt != std::string::npos) {
                std::string fname = trim_ascii(inner.substr(fp + 10, gt - (fp + 10)));
                size_t fend = inner.find("</function>", gt);
                std::string fbody = inner.substr(gt + 1, fend == std::string::npos ? std::string::npos : fend - (gt + 1));
                JVal args; args.type = JVal::OBJ;
                const JVal* props = nullptr;
                auto it = schema_props.find(fname);
                if (it != schema_props.end()) props = it->second;
                size_t ppos = 0;
                while (true) {
                    size_t pa = fbody.find("<parameter=", ppos);
                    if (pa == std::string::npos) break;
                    size_t pgt = fbody.find('>', pa + 11);
                    if (pgt == std::string::npos) break;
                    std::string pname = trim_ascii(fbody.substr(pa + 11, pgt - (pa + 11)));
                    size_t pclose = fbody.find("</parameter>", pgt + 1);
                    if (pclose == std::string::npos) break;
                    std::string pval = trim_ws(fbody.substr(pgt + 1, pclose - (pgt + 1)));
                    const JVal* pschema = (props && props->type == JVal::OBJ) ? props->find(pname.c_str()) : nullptr;
                    args.obj.emplace_back(pname, coerce_param_value(pval, pschema));
                    ppos = pclose + 12;
                }
                ParsedToolCallOut o;
                o.id = "call_" + random_hex(12);
                o.name = fname;
                o.arguments_json = json_dump_py(args);
                out_calls.push_back(o);
                found_any = true;
                parsed = true;
            }
        }
        if (!parsed) {
            // Hermes JSON: {"name": ..., "arguments": ...}
            JVal obj;
            JsonParser jp(inner.data(), inner.size());
            if (jp.parse(obj) && obj.type == JVal::OBJ) {
                const JVal* nm = obj.find("name");
                if (nm) {
                    ParsedToolCallOut o;
                    o.id = "call_" + random_hex(12);
                    o.name = jval_to_py_str(nm);
                    const JVal* ra = obj.find("arguments");
                    if (ra && ra->type == JVal::STR) o.arguments_json = ra->str;
                    else if (ra) o.arguments_json = json_dump_py(*ra);
                    else o.arguments_json = "{}";
                    out_calls.push_back(o);
                    found_any = true;
                }
            }
        }
    }
    if (!found_any) {
        if (allow_bare_json && q4_bare_json_tool_fallback_enabled() &&
            try_parse_bare_json_tool_calls(content_raw, tools, out_calls)) {
            cleaned.clear();
            content_is_null = true;
            return;
        }
        cleaned = content_raw;
        return;
    }
    cleaned_acc += content_raw.substr(pos);
    cleaned = trim_ws(cleaned_acc);
    if (cleaned.empty()) content_is_null = true;
}

// ---- stop filter + id text stream for /v1/completions SSE ----
class StopFilter {
public:
    explicit StopFilter(const std::vector<std::string>& stops) {
        for (const auto& s : stops) if (!s.empty()) stops_.push_back(s);
    }
    std::pair<std::string, std::string> feed(const std::string& text) {
        if (matched_) return {"", matched_stop_};
        if (stops_.empty()) return {text, ""};
        buf_ += text;
        size_t best_pos = std::string::npos;
        std::string best_stop;
        for (const auto& ss : stops_) {
            size_t p = buf_.find(ss);
            if (p != std::string::npos && (best_pos == std::string::npos || p < best_pos)) {
                best_pos = p;
                best_stop = ss;
            }
        }
        if (best_pos != std::string::npos) {
            std::string out = buf_.substr(0, best_pos);
            buf_.clear();
            matched_ = true;
            matched_stop_ = best_stop;
            return {out, best_stop};
        }
        size_t hold = 0;
        for (const auto& ss : stops_) {
            size_t hi = std::min(ss.size() - 1, buf_.size());
            for (size_t k = hi; k > 0; --k) {
                if (buf_.compare(buf_.size() - k, k, ss, 0, k) == 0) {
                    hold = std::max(hold, k);
                    break;
                }
            }
        }
        if (hold) {
            std::string out = buf_.substr(0, buf_.size() - hold);
            buf_ = buf_.substr(buf_.size() - hold);
            return {out, ""};
        }
        std::string out = buf_;
        buf_.clear();
        return {out, ""};
    }
    std::string flush() {
        std::string out = buf_;
        buf_.clear();
        return out;
    }
    bool matched() const { return matched_; }
    const std::string& matched_stop() const { return matched_stop_; }
private:
    std::vector<std::string> stops_;
    std::string buf_;
    bool matched_ = false;
    std::string matched_stop_;
};

class IdTextStream {
public:
    IdTextStream(const Qwen4Tokenizer& tok, bool skip_special) : tok_(tok), skip_special_(skip_special) {}
    std::string push(const std::vector<int32_t>& ids, bool force = false) {
        for (int32_t id : ids) ids_.push_back(id);
        std::string full = tok_.decode(ids_, skip_special_);
        std::string stable = force ? full : rstrip_fffd(full);
        std::string delta;
        if (stable.compare(0, emitted_.size(), emitted_) == 0) delta = stable.substr(emitted_.size());
        else delta = stable;
        emitted_ = stable;
        return delta;
    }
    std::string flush() { return push({}, true); }
private:
    static std::string rstrip_fffd(const std::string& s) {
        size_t n = s.size();
        while (n >= 3 && (unsigned char)s[n - 3] == 0xEF && (unsigned char)s[n - 2] == 0xBF && (unsigned char)s[n - 1] == 0xBD) n -= 3;
        return s.substr(0, n);
    }
    const Qwen4Tokenizer& tok_;
    bool skip_special_;
    std::vector<int32_t> ids_;
    std::string emitted_;
};

static bool ends_with_fffd(const std::string& s) {
    size_t n = s.size();
    return n >= 3 && (unsigned char)s[n - 3] == 0xEF && (unsigned char)s[n - 2] == 0xBF && (unsigned char)s[n - 1] == 0xBD;
}

// ============================================================================
// POST /v1/chat/completions
// ============================================================================
static void handle_chat_completions(ServerState& st, int cfd, const HttpRequest& req) {
    JVal root;
    {
        JsonParser jp(req.body.data(), req.body.size());
        if (!jp.parse(root) || root.type != JVal::OBJ) {
            send_json(cfd, 400, "Bad Request", make_error_body("invalid JSON body"));
            return;
        }
    }

    // First-token chat logprobs / top_logprobs validation (IPC flag 8, PR #26 parity)
    int logprobs_top = -1;
    {
        const JVal* lp_j = root.find("logprobs");
        const JVal* top_j = root.find("top_logprobs");
        if (lp_j && lp_j->type != JVal::NUL && lp_j->type != JVal::BOOL) {
            send_json(cfd, 400, "Bad Request", make_error_body("logprobs must be a boolean"));
            return;
        }
        int64_t top_v = 0;
        bool has_top = (top_j && top_j->type != JVal::NUL);
        if (has_top) {
            bool is_int = (top_j->type == JVal::NUM &&
                           top_j->num_raw.find('.') == std::string::npos &&
                           top_j->num_raw.find('e') == std::string::npos &&
                           top_j->num_raw.find('E') == std::string::npos);
            top_v = is_int ? jval_to_int(top_j, -1) : -1;
            if (!is_int || top_v < 0 || top_v > 20) {
                send_json(cfd, 400, "Bad Request", make_error_body("top_logprobs must be an integer from 0 to 20"));
                return;
            }
        }
        bool lp_on = (lp_j && lp_j->type == JVal::BOOL && lp_j->b);
        if (!lp_on) {
            if (has_top && top_v > 0) {
                send_json(cfd, 400, "Bad Request", make_error_body("top_logprobs requires logprobs=true"));
                return;
            }
        } else {
            logprobs_top = has_top ? (int)top_v : 0;
        }
    }

    const JVal* msgs_j = root.find("messages");
    const JVal* tools_j = root.find("tools");
    bool tools_is_none = (!tools_j || tools_j->type == JVal::NUL);
    bool tools_truthy = tools_j && tools_j->type == JVal::ARR && !tools_j->arr.empty();

    bool orig_all_string = true;
    if (msgs_j && msgs_j->type == JVal::ARR) {
        for (const auto& m : msgs_j->arr) {
            if (m.type != JVal::OBJ) { orig_all_string = false; break; }
            const JVal* cj = m.find("content");
            if (!cj || cj->type != JVal::STR) { orig_all_string = false; break; }
            if (m.obj.size() != 2 || !m.find("role")) { orig_all_string = false; break; }
        }
    } else {
        orig_all_string = false;
    }
    (void)orig_all_string;
    (void)tools_is_none;

    std::vector<ChatMessage> messages;
    std::vector<MediaInput> media_inputs;
    std::string nerr;
    normalize_messages(msgs_j, messages, media_inputs, nerr);

    // Cross-turn assistant-message tool-call dedup guard (#40 / #42)
    bool dedup_tool_calls = env_flag_default_true("ALDRISE_DEDUP_TOOL_CALLS");
    if (const JVal* dtc = root.find("dedup_tool_calls")) {
        if (dtc->type != JVal::NUL) dedup_tool_calls = jval_truthy(dtc);
    }
    int max_dup_cap = env_int_default("ALDRISE_MAX_DUP_TOOL_CALLS", 4);
    if (const JVal* mdc = root.find("max_duplicate_tool_calls")) {
        if (mdc->type == JVal::BOOL) {
            send_json(cfd, 400, "Bad Request", make_error_body("max_duplicate_tool_calls must be a non-negative integer"));
            return;
        }
        if (mdc->type != JVal::NUL) {
            bool ok_num = (mdc->type == JVal::NUM &&
                           mdc->num_raw.find('.') == std::string::npos &&
                           mdc->num_raw.find('e') == std::string::npos &&
                           mdc->num_raw.find('E') == std::string::npos);
            int64_t v = ok_num ? jval_to_int(mdc, -1) : -1;
            if (!ok_num || v < 0 || v > 1000000) {
                send_json(cfd, 400, "Bad Request", make_error_body("max_duplicate_tool_calls must be a non-negative integer"));
                return;
            }
            max_dup_cap = (int)v;
        }
    }
    ToolLoopAnalysis loop_info;
    if (dedup_tool_calls && !messages.empty()) {
        loop_info = analyze_trailing_tool_loop(messages);
        if (max_dup_cap > 0 && loop_info.trailing_dup_count >= max_dup_cap) {
            std::string lmsg = "Cross-turn duplicate tool-call loop detected: '" + loop_info.last_tool_name +
                               "' was repeated " + std::to_string(loop_info.trailing_dup_count) +
                               " consecutive turns with identical arguments (max_duplicate_tool_calls=" +
                               std::to_string(max_dup_cap) + "). Act on the existing tool result or adjust max_duplicate_tool_calls.";
            send_json(cfd, 400, "Bad Request", make_error_body(lmsg, "loop_detected_error"));
            return;
        }
        if (loop_info.trailing_dup_count >= 2) {
            ChatMessage guard_msg;
            guard_msg.role = "system";
            guard_msg.content = "[Loop guard] You already called `" + loop_info.last_tool_name + "` " +
                                std::to_string(loop_info.trailing_dup_count) +
                                " consecutive times with identical arguments and received the tool result above";
            if (!loop_info.last_tool_snippet.empty()) {
                guard_msg.content += " (`" + loop_info.last_tool_snippet + "`)";
            }
            guard_msg.content += ". Do NOT call `" + loop_info.last_tool_name +
                                 "` with the same arguments again. Use the result you already have or conclude.";
            messages.push_back(std::move(guard_msg));
        }
    }

    // Template kwargs resolution (mirrors server_ipc.py lines 1975-2014)
    bool has_enable = false, enable = false;
    bool has_effort = false;
    std::string effort;
    bool explicit_think_set = false;
    bool preserve_thinking = true;
    bool add_generation_prompt = true;
    const JVal* extra_tpl = root.find("chat_template_kwargs");
    if (extra_tpl && extra_tpl->type == JVal::OBJ) {
        for (const auto& kv : extra_tpl->obj) {
            if (kv.first == "enable_thinking") {
                has_enable = true;
                enable = jval_truthy(&kv.second);
                explicit_think_set = true;
            } else if (kv.first == "reasoning_effort") {
                if (kv.second.type == JVal::NUL) { has_effort = false; effort.clear(); }
                else if (kv.second.type == JVal::STR) { has_effort = true; effort = kv.second.str; }
                else { has_effort = true; effort = jval_to_py_str(&kv.second); }
            } else if (kv.first == "preserve_thinking") {
                if (kv.second.type == JVal::NUL) preserve_thinking = true;
                else preserve_thinking = jval_truthy(&kv.second);
            } else if (kv.first == "add_generation_prompt") {
                add_generation_prompt = jval_truthy(&kv.second);
            }
        }
    }
    std::string re_raw = "";
    {
        const JVal* re_j = root.find("reasoning_effort");
        if (re_j && re_j->type != JVal::NUL) re_raw = lower_ascii(trim_ascii(jval_to_py_str(re_j)));
    }
    if (!explicit_think_set) {
        const JVal* et = root.find("enable_thinking");
        if (et && et->type != JVal::NUL) {
            has_enable = true;
            enable = jval_truthy(et);
            explicit_think_set = true;
        }
    }
    if (!explicit_think_set) {
        const JVal* th = root.find("thinking");
        if (th && th->type == JVal::OBJ) {
            const JVal* ty = th->find("type");
            if (ty && ty->type == JVal::STR && ty->str == "disabled") {
                has_enable = true;
                enable = false;
                explicit_think_set = true;
            }
        }
    }
    if (!explicit_think_set) {
        if (re_raw == "none" || re_raw == "off" || re_raw == "disabled") {
            has_enable = true;
            enable = false;
            explicit_think_set = true;
            has_effort = true;
            effort = "off";
        } else if (re_raw == "xhigh" || re_raw == "high" || re_raw == "low") {
            has_effort = true;
            effort = re_raw;
        } else if (re_raw == "medium") {
            has_effort = true;
            effort = "high";
        }
    }
    bool is_title_gen = is_title_gen_request(messages, tools_truthy);
    if (is_title_gen && !explicit_think_set) {
        has_enable = true;
        enable = false;
        has_effort = true;
        effort = "off";
    }
    // Reconcile conflicting enable_thinking + reasoning_effort
    if (has_enable && !enable) {
        has_effort = true;
        effort = "off";
    } else if (has_effort && (effort == "low" || effort == "high" || effort == "xhigh")) {
        has_enable = true;
        enable = true;
    }

    ChatTemplateOptions opts;
    opts.has_enable_thinking = has_enable;
    opts.enable_thinking = enable;
    opts.has_reasoning_effort = has_effort;
    opts.reasoning_effort = effort;
    opts.preserve_thinking = preserve_thinking;
    opts.add_generation_prompt = add_generation_prompt;
    opts.tools = tools_truthy ? tools_j : nullptr;

    std::vector<int32_t> prompt_ids;
    bool prompt_ends_with_think = false;
    std::string terr;
    if (!st.tok.encode_chat(messages, opts, prompt_ids, prompt_ends_with_think, terr)) {
        send_json(cfd, 400, "Bad Request", make_error_body(terr));
        return;
    }
    std::vector<uint8_t> vis_payload;
    if (!media_inputs.empty()) {
        std::vector<EncodedVisual> enc_imgs;
        std::vector<EncodedVisual> enc_vids;
        for (const auto& mi : media_inputs) {
            q4_media::PreprocessedVisual pv;
            std::string merr;
            bool ok_pre = mi.is_video
                ? q4_media::preprocess_video_src(mi.src, mi.video_frames, mi.fps, pv, merr)
                : q4_media::preprocess_image_src(mi.src, pv, merr);
            if (!ok_pre) {
                send_json(cfd, 400, "Bad Request", make_error_body("media preprocess failed: " + merr));
                return;
            }
            EncodedVisual ev;
            if (!st.vision.encode_preprocessed(pv, mi.is_video, ev, merr)) {
                send_json(cfd, 500, "Internal Server Error", make_error_body("vision encode failed: " + merr, "server_error"));
                return;
            }
            if (mi.is_video) enc_vids.push_back(std::move(ev));
            else enc_imgs.push_back(std::move(ev));
        }

        std::vector<int32_t> exp_ids;
        exp_ids.reserve(prompt_ids.size() + 4096);
        std::vector<int32_t> pos3;
        pos3.reserve((prompt_ids.size() + 4096) * 3);
        struct SpanWire {
            uint32_t start_pos;
            uint32_t num_toks;
            uint64_t img_hash;
            const uint16_t* emb_ptr;
        };
        std::vector<SpanWire> spans;
        int32_t cur_pos = 0;
        size_t img_idx = 0, vid_idx = 0;

        auto push_1d = [&](int32_t tid) {
            exp_ids.push_back(tid);
            pos3.push_back(cur_pos);
            pos3.push_back(cur_pos);
            pos3.push_back(cur_pos);
            cur_pos += 1;
        };

        for (size_t i = 0; i < prompt_ids.size(); ++i) {
            const int32_t tid = prompt_ids[i];
            if (tid == st.tok.id_image_pad) {
                if (img_idx >= enc_imgs.size()) {
                    send_json(cfd, 400, "Bad Request", make_error_body("image placeholder count mismatch"));
                    return;
                }
                const EncodedVisual& ev = enc_imgs[img_idx++];
                uint32_t start_seq = static_cast<uint32_t>(exp_ids.size());
                exp_ids.insert(exp_ids.end(), ev.n_vis, st.tok.id_image_pad);
                for (uint32_t h_i = 0; h_i < ev.llm_h; ++h_i) {
                    int32_t ph = cur_pos + static_cast<int32_t>(h_i);
                    for (uint32_t w_i = 0; w_i < ev.llm_w; ++w_i) {
                        pos3.push_back(cur_pos);
                        pos3.push_back(ph);
                        pos3.push_back(cur_pos + static_cast<int32_t>(w_i));
                    }
                }
                cur_pos += static_cast<int32_t>(std::max(ev.llm_h, ev.llm_w));
                spans.push_back({start_seq, ev.n_vis, ev.content_hash, ev.embeds_bf16.data()});
            } else if (tid == st.tok.id_vision_start && i + 2 < prompt_ids.size() &&
                       prompt_ids[i + 1] == st.tok.id_video_pad && prompt_ids[i + 2] == st.tok.id_vision_end) {
                // Exact Qwen4VLProcessor video expansion: <t.x seconds><|vision_start|><|video_pad|>*frame_seqlen<|vision_end|>
                if (vid_idx >= enc_vids.size()) {
                    send_json(cfd, 400, "Bad Request", make_error_body("video placeholder count mismatch"));
                    return;
                }
                const EncodedVisual& ev = enc_vids[vid_idx++];
                const uint32_t frame_seqlen = ev.llm_h * ev.llm_w;
                for (uint32_t ft = 0; ft < ev.llm_t; ++ft) {
                    double ts = (ft < ev.pair_timestamps_s.size()) ? ev.pair_timestamps_s[ft] : double(ft);
                    char ts_buf[48];
                    std::snprintf(ts_buf, sizeof(ts_buf), "<%.1f seconds>", ts);
                    std::vector<int32_t> ts_ids = st.tok.encode_text(ts_buf, false);
                    for (int32_t ttid : ts_ids) push_1d(ttid);
                    push_1d(st.tok.id_vision_start);
                    uint32_t start_seq = static_cast<uint32_t>(exp_ids.size());
                    exp_ids.insert(exp_ids.end(), frame_seqlen, st.tok.id_video_pad);
                    for (uint32_t h_i = 0; h_i < ev.llm_h; ++h_i) {
                        int32_t ph = cur_pos + static_cast<int32_t>(h_i);
                        for (uint32_t w_i = 0; w_i < ev.llm_w; ++w_i) {
                            pos3.push_back(cur_pos);
                            pos3.push_back(ph);
                            pos3.push_back(cur_pos + static_cast<int32_t>(w_i));
                        }
                    }
                    cur_pos += static_cast<int32_t>(std::max(ev.llm_h, ev.llm_w));
                    uint64_t fhash = (ev.content_hash ^ (uint64_t(ft + 1) * 0x9e3779b97f4a7c15ULL)) | 1ULL;
                    const uint16_t* fptr = ev.embeds_bf16.data() + static_cast<size_t>(ft) * frame_seqlen * 2048ULL;
                    spans.push_back({start_seq, frame_seqlen, fhash, fptr});
                    push_1d(st.tok.id_vision_end);
                }
                i += 2;  // consumed <|vision_start|><|video_pad|><|vision_end|>
            } else {
                push_1d(tid);
            }
        }
        if (img_idx != enc_imgs.size() || vid_idx != enc_vids.size() || spans.size() > 256u) {
            send_json(cfd, 400, "Bad Request", make_error_body("multimodal span count mismatch or exceeded 256 spans"));
            return;
        }
        prompt_ids.swap(exp_ids);
        const int32_t mrope_delta = cur_pos - static_cast<int32_t>(prompt_ids.size());
        const uint32_t n_sp = static_cast<uint32_t>(spans.size());
        size_t total_bytes = sizeof(int32_t) + sizeof(uint32_t) + pos3.size() * sizeof(int32_t);
        for (const auto& sp : spans) total_bytes += 16ULL + static_cast<size_t>(sp.num_toks) * 2048ULL * sizeof(uint16_t);
        vis_payload.resize(total_bytes);
        uint8_t* wp = vis_payload.data();
        std::memcpy(wp, &mrope_delta, sizeof(int32_t)); wp += sizeof(int32_t);
        std::memcpy(wp, &n_sp, sizeof(uint32_t)); wp += sizeof(uint32_t);
        for (const auto& sp : spans) {
            std::memcpy(wp, &sp.start_pos, 4); wp += 4;
            std::memcpy(wp, &sp.num_toks, 4); wp += 4;
            std::memcpy(wp, &sp.img_hash, 8); wp += 8;
            size_t eb = static_cast<size_t>(sp.num_toks) * 2048ULL * sizeof(uint16_t);
            std::memcpy(wp, sp.emb_ptr, eb); wp += eb;
        }
        std::memcpy(wp, pos3.data(), pos3.size() * sizeof(int32_t));
    }
    if ((int64_t)prompt_ids.size() >= st.max_ctx) {
        send_json(cfd, 400, "Bad Request", make_error_body(
            "prompt_tokens (" + std::to_string(prompt_ids.size()) + ") exceeds engine max_ctx (" +
            std::to_string(st.max_ctx) + "); at least 1 output token slot is required."));
        return;
    }
    int64_t raw_max_tokens = extract_max_tokens(root, 16384);
    int64_t max_tokens = raw_max_tokens;
    if (is_title_gen && max_tokens > 64) max_tokens = 64;
    int64_t avail = (int64_t)st.max_ctx - (int64_t)prompt_ids.size();
    if (max_tokens < 1) max_tokens = 1;
    if (max_tokens > avail) max_tokens = avail;
    Sampling smp = extract_sampling(root, st.default_rsm);
    if (smp.invalid_repetition_penalty) {
        send_json(cfd, 400, "Bad Request", make_error_body("repetition_penalty must be a finite number in (0, 10]"));
        return;
    }
    if (dedup_tool_calls && loop_info.trailing_dup_count >= 2) {
        smp.repetition_penalty = std::max(smp.repetition_penalty, 1.10f);
        smp.presence_penalty = std::max(smp.presence_penalty, 0.4f);
    }
    const bool allow_bare_json_tc = tools_truthy && !prompt_ends_with_think && q4_bare_json_tool_fallback_enabled();
    bool stream = root.bool_or("stream", false);
    bool ignore_eos = root.bool_or("ignore_eos", false);
    uint32_t req_eos = ignore_eos ? 0x7FFFFFFFu : (uint32_t)st.tok.id_eos;
    uint64_t cache_salt_u64 = effective_cache_salt(root);
    std::string req_id = "chatcmpl-" + random_hex(16);
    long long created = (long long)std::time(nullptr);
    bool title_fast = prompt_ids.size() <= 2048 && (is_title_gen ||
        ([&]() {
            const JVal* tf = root.find("title_fast");
            if (!tf) return false;
            if (tf->type == JVal::NUM) return jval_to_int(tf, 0) == 1;
            if (tf->type == JVal::STR) return tf->str == "1";
            return false;
        })());
    int req_priority = title_fast ? 1 : 0;
    double req_yield_ms = title_fast ? 50.0 : 0.0;
    std::string eff_re = !re_raw.empty() ? re_raw : (has_effort ? lower_ascii(trim_ascii(effort)) : std::string());
    uint32_t chat_flags = 0;
    if (eff_re == "low" || (max_tokens >= 64 && max_tokens <= 384)) chat_flags |= 2u;
    if (title_fast) chat_flags |= 4u;
    // Flags 8 and 16: the engine scores every generated token on the row it samples from.
    if (logprobs_top >= 0) chat_flags |= 8u | 16u;
    if (!vis_payload.empty()) chat_flags |= 256u;
    std::string model = root.str_or("model", st.served_model_name);

    IpcParams ip;
    ip.max_tokens = (int32_t)max_tokens;
    ip.temp = smp.temp;
    ip.top_p = smp.top_p;
    ip.top_k = smp.top_k;
    ip.seed = smp.seed;
    ip.eos_id = req_eos;
    ip.rsm_mode = smp.rsm_mode;
    ip.presence_penalty = smp.presence_penalty;
    ip.cache_salt = cache_salt_u64;
    ip.flags = chat_flags;
    ip.priority = req_priority;
    ip.yield_ms = req_yield_ms;
    ip.vis_payload = vis_payload.empty() ? nullptr : &vis_payload;
    ip.repetition_penalty = smp.repetition_penalty;

    // Layer-2 post-generation duplicate tool-call intercept (#40 / #42).
    // Returns true if an intercept attempt ran and replaced outputs (possibly clearing cand_tcs).
    auto maybe_intercept_dup_tc = [&](std::vector<ParsedToolCallOut>& cand_tcs,
                                      std::string& cand_clean,
                                      bool& cand_is_null,
                                      std::string& cand_reasoning,
                                      bool& cand_saw_think,
                                      std::vector<int32_t>& cur_gen_ids,
                                      IpcStats& cur_stats,
                                      bool stream_abort_check) -> bool {
        if (!dedup_tool_calls || loop_info.trailing_dup_count < 1 || loop_info.last_tc_sig.empty()) return false;
        if (!media_inputs.empty() || logprobs_top >= 0 || ignore_eos) return false;
        if (cand_tcs.empty() || canonical_parsed_tc_sig(cand_tcs) != loop_info.last_tc_sig) return false;

        std::vector<ChatMessage> retry_msgs = messages;
        ChatMessage warn_msg;
        warn_msg.role = "system";
        warn_msg.content = "[Loop guard] You just attempted to re-run `" + loop_info.last_tool_name +
                           "` with the exact same arguments as the previous turn";
        if (!loop_info.last_tool_snippet.empty()) {
            warn_msg.content += ", which already returned: `" + loop_info.last_tool_snippet + "`";
        }
        warn_msg.content += ". Do NOT re-run that identical tool call. Act on the existing tool result or provide your final response.";
        retry_msgs.push_back(std::move(warn_msg));

        std::vector<int32_t> retry_prompt_ids;
        bool retry_ends_think = false;
        std::string rterr;
        if (!st.tok.encode_chat(retry_msgs, opts, retry_prompt_ids, retry_ends_think, rterr) ||
            (int64_t)retry_prompt_ids.size() >= st.max_ctx) {
            cand_tcs.clear();
            cand_clean = "Stopped repeated identical tool call `" + loop_info.last_tool_name +
                         "`; act on the existing tool result or adjust parameters.";
            cand_is_null = false;
            return true;
        }

        IpcParams retry_ip = ip;
        int64_t ravail = (int64_t)st.max_ctx - (int64_t)retry_prompt_ids.size();
        retry_ip.max_tokens = (int32_t)std::max<int64_t>(1, std::min<int64_t>(ip.max_tokens, ravail));
        retry_ip.repetition_penalty = std::max(ip.repetition_penalty, 1.12f);
        retry_ip.presence_penalty = std::max(ip.presence_penalty, 0.5f);
        retry_ip.seed = ip.seed ^ 0x9e3779b97f4a7c15ULL;

        std::vector<int32_t> rgen_ids;
        IpcStats rstats;
        rstats.wait_ms = st.slots.acquire(req_priority);
        std::string rierr;
        bool rok = ipc_generate(st.sock_path, retry_prompt_ids, retry_ip, stream_abort_check ? cfd : -1,
            [&](const std::vector<int32_t>& burst) {
                rgen_ids.insert(rgen_ids.end(), burst.begin(), burst.end());
                return true;
            }, rstats, rierr);
        st.slots.release();

        if (!rok || rstats.evicted || rgen_ids.empty()) {
            cand_tcs.clear();
            cand_clean = "Stopped repeated identical tool call `" + loop_info.last_tool_name +
                         "`; act on the existing tool result or adjust parameters.";
            cand_is_null = false;
            return true;
        }

        bool rsaw_think = false;
        std::string rreasoning, rcontent_raw;
        split_qwen3_reasoning(st.tok, rgen_ids, retry_ends_think, tools_truthy,
                              rsaw_think, rreasoning, rcontent_raw);
        std::string rclean;
        bool ris_null = false;
        std::vector<ParsedToolCallOut> rtcs;
        if (tools_truthy) {
            parse_tool_calls_output(rcontent_raw, tools_j, rclean, ris_null, rtcs,
                                    tools_truthy && !retry_ends_think && q4_bare_json_tool_fallback_enabled());
        } else {
            rclean = rcontent_raw;
        }

        if (!rtcs.empty() && canonical_parsed_tc_sig(rtcs) == loop_info.last_tc_sig) {
            cand_tcs.clear();
            cand_clean = !rclean.empty()
                ? rclean
                : ("Stopped repeated identical tool call `" + loop_info.last_tool_name +
                   "`; act on the existing tool result or adjust parameters.");
            cand_is_null = false;
        } else {
            cand_tcs = std::move(rtcs);
            cand_clean = std::move(rclean);
            cand_is_null = ris_null;
            cand_reasoning = std::move(rreasoning);
            cand_saw_think = rsaw_think;
        }
        cur_gen_ids = std::move(rgen_ids);
        cur_stats.decode_ms += rstats.decode_ms;
        cur_stats.prefill_ms += rstats.prefill_ms;
        return true;
    };

    if (!stream) {
        std::vector<int32_t> gen_ids;
        IpcStats stats;
        if (req_yield_ms > 0.0) std::this_thread::sleep_for(std::chrono::milliseconds((long long)req_yield_ms));
        double wait_ms = st.slots.acquire(req_priority);
        int active_now = st.slots.snapshot().first;
        st.metrics.note_concurrency(active_now);
        bool saw_batch = active_now >= 2;
        stats.wait_ms = wait_ms;
        std::string ierr;
        std::string lp_stop;
        bool ok = ipc_generate(st.sock_path, prompt_ids, ip, -1,
            [&](const std::vector<int32_t>& burst) {
                gen_ids.insert(gen_ids.end(), burst.begin(), burst.end());
                if (logprobs_top >= 0) {
                    // Stop at the first token without its record instead of generating the rest.
                    const size_t k = gen_ids.size() - 1;
                    if (k >= stats.tok_lps.size() || stats.tok_lps[k].empty())
                        lp_stop = "logprobs are not available in this engine configuration (TP=1 with the BF16 lm_head only)";
                    else if (stats.tok_lps[k][0].id != gen_ids[k])
                        lp_stop = "engine logprobs do not belong to the emitted token";
                    if (!lp_stop.empty()) return false;
                }
                return true;
            }, stats, ierr);
        st.slots.release();
        if (stats.evicted) {
            send_evicted_json(cfd);
            return;
        }
        if (!ok && !lp_stop.empty()) {
            const bool mismatch = lp_stop.rfind("engine", 0) == 0;
            send_json(cfd, mismatch ? 500 : 501, mismatch ? "Internal Server Error" : "Not Implemented",
                      make_error_body(lp_stop, "server_error"));
            return;
        }
        if (!ok) {
            send_json(cfd, 502, "Bad Gateway", make_error_body(ierr, "server_error"));
            return;
        }
        stats.saw_batch = saw_batch;
        st.metrics.record(prompt_ids.size(), gen_ids.size(), stats, saw_batch);

        bool saw_think = false;
        std::string reasoning, content_raw;
        split_qwen3_reasoning(st.tok, gen_ids, prompt_ends_with_think, tools_truthy,
                              saw_think, reasoning, content_raw);
        std::string content_clean;
        bool content_is_null = false;
        std::vector<ParsedToolCallOut> tool_calls;
        if (tools_truthy) {
            parse_tool_calls_output(content_raw, tools_j, content_clean, content_is_null, tool_calls, allow_bare_json_tc);
        } else {
            content_clean = content_raw;
        }
        maybe_intercept_dup_tc(tool_calls, content_clean, content_is_null, reasoning, saw_think, gen_ids, stats, false);
        bool has_eos = !gen_ids.empty() && !ignore_eos && is_eos_stop_set(st.tok, gen_ids.back());
        bool emit_tool_calls = !tool_calls.empty() && !ignore_eos;
        std::string finish_reason;
        if (emit_tool_calls) finish_reason = "tool_calls";
        else finish_reason = has_eos ? "stop" : "length";

        std::string first_lp_json;
        if (logprobs_top >= 0) {
            std::string why = check_token_logprobs(gen_ids, stats.tok_lps);
            if (!why.empty()) {
                const bool mismatch = why.rfind("engine", 0) == 0;
                send_json(cfd, mismatch ? 500 : 501, mismatch ? "Internal Server Error" : "Not Implemented",
                          make_error_body(why, "server_error"));
                return;
            }
            first_lp_json = ",\"logprobs\":{\"content\":[" + chat_logprob_items(st.tok, stats.tok_lps, 0, logprobs_top) + "]}";
        }

        std::string body;
        body.reserve(content_clean.size() * 2 + first_lp_json.size() + 512);
        body += "{\"id\":\"" + req_id + "\",\"object\":\"chat.completion\",\"created\":" + std::to_string(created) +
                ",\"model\":\"" + json_escape(model) + "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":";
        if (content_is_null) body += "null";
        else body += "\"" + json_escape(content_clean) + "\"";
        if (saw_think) {
            body += ",\"reasoning_content\":\"" + json_escape(reasoning) + "\"";
        }
        if (emit_tool_calls) {
            body += ",\"tool_calls\":[";
            for (size_t i = 0; i < tool_calls.size(); ++i) {
                if (i) body += ",";
                body += "{\"id\":\"" + tool_calls[i].id + "\",\"type\":\"function\",\"function\":{\"name\":\"" +
                        json_escape(tool_calls[i].name) + "\",\"arguments\":\"" + json_escape(tool_calls[i].arguments_json) + "\"}}";
            }
            body += "]";
        }
        body += "}" + first_lp_json + ",\"finish_reason\":\"" + finish_reason + "\"}],\"usage\":";
        body += build_usage_json(prompt_ids.size(), gen_ids.size(), stats);
        body += "}";
        send_json(cfd, 200, "OK", body);
        return;
    }

    // ---------------- streaming SSE ----------------
    if (!send_sse_headers(cfd)) return;
    if (req_yield_ms > 0.0) std::this_thread::sleep_for(std::chrono::milliseconds((long long)req_yield_ms));
    double wait_ms = st.slots.acquire(req_priority);
    int active_now = st.slots.snapshot().first;
    st.metrics.note_concurrency(active_now);
    bool saw_batch = active_now >= 2;

    std::vector<int32_t> gen_ids;
    bool in_think = prompt_ends_with_think;
    std::vector<int32_t> utf8_buf;
    bool client_ok = true;
    // Tool calls (#27): with tools in the request, everything from the <tool_call> token on is
    // held back and parsed at the end with the same parser as the non-streaming path, then sent
    // as OpenAI delta.tool_calls. Whitespace-only content is held until real text follows, so the
    // "\n\n" the model writes before a tool call does not reach the client as content.
    bool tc_mode = false;
    std::vector<int32_t> tc_ids;
    std::string ws_hold;
    bool bare_json_disarmed = !allow_bare_json_tc;
    std::string bare_json_buf;
    auto last_frame_t = std::chrono::steady_clock::now();

    auto send_frame = [&](const std::string& js) -> bool {
        std::string frame = "data: " + js + "\n\n";
        if (!send_sse_chunk(cfd, frame)) { client_ok = false; return false; }
        last_frame_t = std::chrono::steady_clock::now();
        return true;
    };
    // With logprobs, each chunk carries the entries of the tokens received since the previous chunk.
    std::vector<std::vector<FirstTokLogprob>> lps;
    size_t lp_sent = 0;
    auto lp_field = [&]() -> std::string {
        if (logprobs_top < 0 || lp_sent >= lps.size()) return "";
        std::string f = ",\"logprobs\":{\"content\":[" + chat_logprob_items(st.tok, lps, lp_sent, logprobs_top) + "]}";
        lp_sent = lps.size();
        return f;
    };
    auto send_raw_delta = [&](const std::string& text, bool think_phase) -> bool {
        std::string chunk = "{\"id\":\"" + req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                            std::to_string(created) + ",\"model\":\"" + json_escape(model) + "\",\"choices\":[{\"index\":0,\"delta\":{";
        if (think_phase) chunk += "\"reasoning_content\":\"" + json_escape(text) + "\"";
        else chunk += "\"content\":\"" + json_escape(text) + "\"";
        chunk += "}" + lp_field() + ",\"finish_reason\":null}]}";
        return send_frame(chunk);
    };
    auto send_delta = [&](const std::string& text, bool think_phase) -> bool {
        if (!tools_truthy || think_phase) return send_raw_delta(text, think_phase);
        if (text.find_first_not_of(" \t\r\n") == std::string::npos) {
            if (!bare_json_disarmed && !bare_json_buf.empty()) {
                bare_json_buf += text;
                if (bare_json_buf.size() > 16384u) {
                    bare_json_disarmed = true;
                    std::string out = ws_hold + bare_json_buf;
                    ws_hold.clear();
                    bare_json_buf.clear();
                    return send_raw_delta(out, false);
                }
                return true;
            }
            ws_hold += text;
            return true;
        }
        if (!bare_json_disarmed) {
            if (bare_json_buf.empty()) {
                size_t p0 = text.find_first_not_of(" \t\r\n");
                char c0 = (p0 != std::string::npos) ? text[p0] : '\0';
                if (c0 == '{' || c0 == '[' || c0 == '`') {
                    bare_json_buf += text;
                    return true;
                }
                bare_json_disarmed = true;
            } else {
                bare_json_buf += text;
                if (bare_json_buf.size() > 16384u) {
                    bare_json_disarmed = true;
                    std::string out = ws_hold + bare_json_buf;
                    ws_hold.clear();
                    bare_json_buf.clear();
                    return send_raw_delta(out, false);
                }
                return true;
            }
        }
        if (ws_hold.empty()) return send_raw_delta(text, false);
        std::string joined = ws_hold + text;
        ws_hold.clear();
        return send_raw_delta(joined, false);
    };
    auto send_chunk_delta = [&](const std::string& delta_body) -> bool {
        std::string chunk = "{\"id\":\"" + req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                            std::to_string(created) + ",\"model\":\"" + json_escape(model) + "\",\"choices\":[{\"index\":0,\"delta\":{" +
                            delta_body + "}" + lp_field() + ",\"finish_reason\":null}]}";
        return send_frame(chunk);
    };
    std::function<bool(bool)> flush_utf8 = [&](bool force) -> bool {
        if (utf8_buf.empty()) return true;
        if (utf8_buf.size() == 1 || force) {
            std::string s = st.tok.decode(utf8_buf, true);
            if (!force && ends_with_fffd(s) && utf8_buf.size() < 6) return true;
            utf8_buf.clear();
            if (!s.empty()) return send_delta(s, in_think);
            return true;
        }
        std::string s = st.tok.decode(utf8_buf, true);
        if (!ends_with_fffd(s)) {
            utf8_buf.clear();
            if (!s.empty()) return send_delta(s, in_think);
            return true;
        }
        std::vector<int32_t> pending = utf8_buf;
        utf8_buf.clear();
        for (int32_t tid : pending) {
            utf8_buf.push_back(tid);
            std::string ds = st.tok.decode(utf8_buf, true);
            if (ends_with_fffd(ds) && utf8_buf.size() < 6) continue;
            utf8_buf.clear();
            if (!ds.empty()) {
                if (!send_delta(ds, in_think)) return false;
            }
        }
        return true;
    };

    IpcStats stats;
    stats.wait_ms = wait_ms;
    std::string ierr;
    std::string lp_bad;
    bool ok = ipc_generate(st.sock_path, prompt_ids, ip, cfd,
        [&](const std::vector<int32_t>& burst) -> bool {
            for (int32_t tid : burst) {
                if (logprobs_top >= 0) {
                    // The record for this token was appended to stats.tok_lps before the burst.
                    const size_t k = gen_ids.size();
                    if (k >= stats.tok_lps.size() || stats.tok_lps[k].empty()) {
                        if (lp_bad.empty()) lp_bad = "logprobs are not available in this engine configuration (TP=1 with the BF16 lm_head only)";
                    } else if (stats.tok_lps[k][0].id != tid) {
                        if (lp_bad.empty()) lp_bad = "engine logprobs do not belong to the emitted token";
                    } else if (lp_bad.empty()) {
                        lps.push_back(stats.tok_lps[k]);
                    }
                    if (!lp_bad.empty()) return false;
                }
                gen_ids.push_back(tid);
                if (tc_mode) { tc_ids.push_back(tid); continue; }
                if (tools_truthy && tid == st.tok.id_tool_call_start) {
                    // Same rule as split_qwen3_reasoning: a tool call ends any open think span.
                    if (!flush_utf8(true)) return false;
                    in_think = false;
                    if (!bare_json_buf.empty()) {
                        std::string out = ws_hold + bare_json_buf;
                        ws_hold.clear();
                        bare_json_buf.clear();
                        if (!send_raw_delta(out, false)) return false;
                    }
                    bare_json_disarmed = true;
                    ws_hold.clear();
                    tc_mode = true;
                    tc_ids.push_back(tid);
                    continue;
                }
                if (tid == st.tok.id_think_start) {
                    if (!flush_utf8(true)) return false;
                    in_think = true;
                    continue;
                }
                if (tid == st.tok.id_think_end) {
                    if (!flush_utf8(true)) return false;
                    in_think = false;
                    continue;
                }
                utf8_buf.push_back(tid);
            }
            if (!flush_utf8(false)) return false;
            if ((tc_mode || !bare_json_buf.empty()) &&
                std::chrono::steady_clock::now() - last_frame_t > std::chrono::seconds(5)) {
                // SSE comment: keeps proxies and client read timeouts alive while a long call is held.
                if (!send_sse_chunk(cfd, ": keepalive\n\n", 13)) { client_ok = false; return false; }
                last_frame_t = std::chrono::steady_clock::now();
            }
            return client_ok;
        }, stats, ierr);
    st.slots.release();
    if (!ok || !client_ok) {
        // Client disconnected or IPC error; nothing more can be sent.
        if (stats.evicted && client_ok) {
            if (send_frame(make_evict_body())) send_sse_end(cfd);
        } else if (logprobs_top >= 0 && client_ok) {
            if (send_frame("{\"error\":{\"message\":\"" + json_escape(lp_bad.empty() ? ierr : lp_bad) + "\",\"type\":\"server_error\"}}")) {
                if (send_sse_chunk(cfd, "data: [DONE]\n\n", 14)) send_sse_end(cfd);
            }
        }
        return;
    }
    stats.saw_batch = saw_batch;
    flush_utf8(true);
    st.metrics.record(prompt_ids.size(), gen_ids.size(), stats, saw_batch);

    std::vector<int32_t> stop_set;
    if (!ignore_eos) stop_set = {st.tok.id_eos, 248044, 248046};
    bool hit_eos_stop = false;
    if (!stop_set.empty() && !gen_ids.empty()) {
        int32_t last = gen_ids.back();
        for (int32_t x : stop_set) if (last == x) hit_eos_stop = true;
    }
    std::string finish_reason = hit_eos_stop ? "stop" : "length";

    auto emit_stream_tool_calls = [&](const std::vector<ParsedToolCallOut>& tcs_out) {
        for (size_t i = 0; i < tcs_out.size() && client_ok; ++i) {
            std::string idx = std::to_string(i);
            send_chunk_delta("\"tool_calls\":[{\"index\":" + idx + ",\"id\":\"" + tcs_out[i].id +
                             "\",\"type\":\"function\",\"function\":{\"name\":\"" + json_escape(tcs_out[i].name) +
                             "\",\"arguments\":\"\"}}]");
            send_chunk_delta("\"tool_calls\":[{\"index\":" + idx + ",\"function\":{\"arguments\":\"" +
                             json_escape(tcs_out[i].arguments_json) + "\"}}]");
        }
    };

    if (tc_mode) {
        // Decode the held span the way split_qwen3_reasoning does for the non-streaming path.
        std::vector<int32_t> filtered;
        filtered.reserve(tc_ids.size());
        for (int32_t t : tc_ids) {
            if (t == st.tok.id_eos || t == 248044 || t == 248046) continue;
            filtered.push_back(t);
        }
        std::string tc_raw = st.tok.decode(filtered, false);
        std::string tc_clean;
        bool tc_null = false;
        std::vector<ParsedToolCallOut> tcs;
        parse_tool_calls_output(tc_raw, tools_j, tc_clean, tc_null, tcs);
        std::string dummy_r;
        bool dummy_st = false;
        bool intercepted = maybe_intercept_dup_tc(tcs, tc_clean, tc_null, dummy_r, dummy_st, gen_ids, stats, true);
        if (tcs.empty()) {
            // If intercepted, emit replacement prose; if unparsed, emit raw text as content.
            if (intercepted) {
                if (!tc_clean.empty()) send_raw_delta(tc_clean, false);
                finish_reason = "stop";
            } else {
                if (!tc_raw.empty()) send_raw_delta(tc_raw, false);
            }
        } else {
            if (!tc_null && !tc_clean.empty()) send_raw_delta(tc_clean, false);
            emit_stream_tool_calls(tcs);
            if (!ignore_eos) finish_reason = "tool_calls";
        }
    } else if (!bare_json_buf.empty()) {
        std::string b_clean;
        bool b_null = false;
        std::vector<ParsedToolCallOut> b_tcs;
        parse_tool_calls_output(bare_json_buf, tools_j, b_clean, b_null, b_tcs, true);
        std::string dummy_r;
        bool dummy_st = false;
        bool intercepted = maybe_intercept_dup_tc(b_tcs, b_clean, b_null, dummy_r, dummy_st, gen_ids, stats, true);
        if (!b_tcs.empty()) {
            ws_hold.clear();
            if (!b_null && !b_clean.empty()) send_raw_delta(b_clean, false);
            emit_stream_tool_calls(b_tcs);
            if (!ignore_eos) finish_reason = "tool_calls";
        } else if (intercepted) {
            ws_hold.clear();
            if (!b_clean.empty()) send_raw_delta(b_clean, false);
            finish_reason = "stop";
        } else {
            std::string out = ws_hold + bare_json_buf;
            ws_hold.clear();
            if (!out.empty()) send_raw_delta(out, false);
        }
    } else if (!ws_hold.empty()) {
        send_raw_delta(ws_hold, false);
        ws_hold.clear();
    }

    std::string fin_chunk = "{\"id\":\"" + req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                            std::to_string(created) + ",\"model\":\"" + json_escape(model) +
                            "\",\"choices\":[{\"index\":0,\"delta\":{}" + lp_field() + ",\"finish_reason\":\"" + finish_reason + "\"}]}";
    std::string usage_chunk = "{\"id\":\"" + req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                              std::to_string(created) + ",\"model\":\"" + json_escape(model) + "\",\"choices\":[],\"usage\":" +
                              build_usage_json(prompt_ids.size(), gen_ids.size(), stats) + "}";
    if (client_ok && send_frame(fin_chunk) && send_frame(usage_chunk)) {
        if (send_sse_chunk(cfd, "data: [DONE]\n\n", 14)) send_sse_end(cfd);
    }
    // log line comparable to server_ipc.py
    double d_ms = stats.decode_ms;
    double p_ms = stats.prefill_ms;
    double w_ms = stats.wait_ms;
    int ds = std::max(1, stats.draft_steps);
    double dec_tps = d_ms > 0 ? ((double)gen_ids.size() * 1000.0 / d_ms) : 0.0;
    std::fprintf(stderr,
        "[chat_sse] pt=%zu ct=%zu temp=%.2f top_k=%d pp=%.2f wait=%.2fs prefill=%.2fs dec=%.2fs dec_tok_s=%.1f tok/st=%.2f cache_hits=%d sam=%d batched=%d title_fast=%d\n",
        prompt_ids.size(), gen_ids.size(), smp.temp, smp.top_k, smp.presence_penalty,
        w_ms / 1000.0, p_ms / 1000.0, d_ms / 1000.0, dec_tps,
        (double)gen_ids.size() / (double)ds, stats.prefix_hits, stats.sam_bypass_steps,
        saw_batch ? 1 : 0, title_fast ? 1 : 0);
}

// ============================================================================
// POST /v1/completions
// ============================================================================
static std::string json_float_fmt(double v) {
    if (!std::isfinite(v)) return "null";
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.8g", v);
    return std::string(buf);
}

static void handle_completions(ServerState& st, int cfd, const HttpRequest& req) {
    JVal root;
    {
        JsonParser jp(req.body.data(), req.body.size());
        if (!jp.parse(root) || root.type != JVal::OBJ) {
            send_json(cfd, 400, "Bad Request", make_error_body("invalid JSON body"));
            return;
        }
    }
    if (explicit_zero_max_tokens(root)) {
        send_json(cfd, 400, "Bad Request", make_error_body(
            "max_tokens=0 prompt-only scoring is not supported by the generation IPC; "
            "use prompt_logprobs without echo or send max_tokens>=1"));
        return;
    }
    int64_t max_tokens = extract_max_tokens(root, 4096);
    Sampling smp = extract_sampling(root, st.default_rsm);
    if (smp.invalid_repetition_penalty) {
        send_json(cfd, 400, "Bad Request", make_error_body("repetition_penalty must be a finite number in (0, 10]"));
        return;
    }
    bool stream = root.bool_or("stream", false);
    bool ignore_eos = root.bool_or("ignore_eos", false);
    std::vector<std::string> stop_seqs;
    {
        const JVal* rs = root.find("stop");
        if (rs) {
            if (rs->type == JVal::STR) {
                if (!rs->str.empty()) stop_seqs.push_back(rs->str);
            } else if (rs->type == JVal::ARR) {
                for (const auto& x : rs->arr) if (x.type == JVal::STR && !x.str.empty()) stop_seqs.push_back(x.str);
            }
        }
    }
    uint32_t req_eos = ignore_eos ? 0x7FFFFFFFu : (uint32_t)st.tok.id_eos;
    bool skip_special;
    {
        const JVal* ss = root.find("skip_special_tokens");
        if (ignore_eos && !ss) skip_special = false;
        else if (!ss) skip_special = true;
        else skip_special = jval_truthy(ss);
    }
    uint64_t cache_salt_u64 = effective_cache_salt(root);
    bool want_echo = root.bool_or("echo", false);
    const JVal* raw_plp = root.find("prompt_logprobs");
    if (raw_plp && raw_plp->type == JVal::NUL) raw_plp = nullptr;
    bool want_prompt_lp_field = raw_plp != nullptr;
    if (want_prompt_lp_field) {
        if (raw_plp->type == JVal::BOOL) {
            send_json(cfd, 400, "Bad Request", make_error_body("prompt_logprobs must be an integer >= 0"));
            return;
        }
        if (!(raw_plp->type == JVal::NUM || raw_plp->type == JVal::STR)) {
            send_json(cfd, 400, "Bad Request", make_error_body("prompt_logprobs must be an integer >= 0"));
            return;
        }
        int64_t plp_k = jval_to_int(raw_plp, -999999);
        if (plp_k == -999999) {
            send_json(cfd, 400, "Bad Request", make_error_body("prompt_logprobs must be an integer >= 0"));
            return;
        }
        if (plp_k < 0) {
            send_json(cfd, 400, "Bad Request", make_error_body("prompt_logprobs must be >= 0"));
            return;
        }
        if (plp_k > 0) {
            send_json(cfd, 501, "Not Implemented", make_error_body(
                "top-N prompt_logprobs > 0 is not supported; use prompt_logprobs=0", "server_error"));
            return;
        }
    }
    const JVal* lp_j = root.find("logprobs");
    bool want_lps = (want_echo && lp_j && lp_j->type != JVal::NUL) || want_prompt_lp_field;
    uint32_t flags = want_lps ? 1u : 0u;
    std::string req_id = "cmpl-" + random_hex(16);
    long long created = (long long)std::time(nullptr);

    std::vector<int32_t> prompt_ids;
    bool have_prompt_str = false;
    std::string prompt_str_orig;
    const JVal* pj = root.find("prompt");
    bool ids_from_int_list = false;
    if (pj && pj->type == JVal::INT_ARR && !pj->int_arr.empty()) {
        ids_from_int_list = true;
        prompt_ids = std::move(const_cast<JVal*>(pj)->int_arr);
    } else if (pj && pj->type == JVal::ARR && !pj->arr.empty() && pj->arr[0].type == JVal::NUM) {
        ids_from_int_list = true;
        prompt_ids.reserve(pj->arr.size());
        for (const auto& x : pj->arr) {
            if (x.type == JVal::NUM) prompt_ids.push_back((int32_t)jval_to_int(&x, 0));
        }
    } else {
        std::string prompt_text;
        if (!pj) prompt_text = "";
        else if (pj->type == JVal::STR) prompt_text = pj->str;
        else if (pj->type == JVal::NUL) prompt_text = "None";
        else if (pj->type == JVal::INT_ARR) prompt_text = "";
        else if (pj->type == JVal::ARR) {
            if (!pj->arr.empty()) {
                if (pj->arr[0].type == JVal::STR) prompt_text = pj->arr[0].str;
                else prompt_text = jval_to_py_str(&pj->arr[0]);
            } else prompt_text = "";
        } else {
            prompt_text = jval_to_py_str(pj);
        }
        have_prompt_str = true;
        prompt_str_orig = prompt_text;
        bool add_special_tokens = false;
        const JVal* ast = root.find("add_special_tokens");
        if (ast) add_special_tokens = jval_truthy(ast);
        prompt_ids = st.tok.encode_text(prompt_text, true);
        (void)add_special_tokens;
    }
    (void)ids_from_int_list;
    if (prompt_ids.empty()) prompt_ids.push_back((int32_t)st.tok.id_eos);
    if ((int64_t)prompt_ids.size() >= st.max_ctx) {
        send_json(cfd, 400, "Bad Request", make_error_body(
            "prompt_tokens (" + std::to_string(prompt_ids.size()) + ") exceeds engine max_ctx (" +
            std::to_string(st.max_ctx) + "); at least 1 output token slot is required."));
        return;
    }
    int64_t avail = (int64_t)st.max_ctx - (int64_t)prompt_ids.size();
    if (max_tokens < 1) max_tokens = 1;
    if (max_tokens > avail) max_tokens = avail;
    std::string model = root.str_or("model", st.served_model_name);

    IpcParams ip;
    ip.max_tokens = (int32_t)max_tokens;
    ip.temp = smp.temp;
    ip.top_p = smp.top_p;
    ip.top_k = smp.top_k;
    ip.seed = smp.seed;
    ip.eos_id = req_eos;
    ip.rsm_mode = smp.rsm_mode;
    ip.presence_penalty = smp.presence_penalty;
    ip.cache_salt = cache_salt_u64;
    ip.flags = stream ? 0u : flags;
    ip.repetition_penalty = smp.repetition_penalty;

    auto apply_stops = [&](const std::string& text, std::string& matched) -> std::string {
        matched.clear();
        if (stop_seqs.empty()) return text;
        size_t best_pos = std::string::npos;
        std::string best_stop;
        for (const auto& ss : stop_seqs) {
            size_t p = text.find(ss);
            if (p != std::string::npos && (best_pos == std::string::npos || p < best_pos)) {
                best_pos = p;
                best_stop = ss;
            }
        }
        if (best_pos == std::string::npos) return text;
        matched = best_stop;
        return text.substr(0, best_pos);
    };

    if (!stream) {
        std::vector<int32_t> gen_ids;
        IpcStats stats;
        double wait_ms = st.slots.acquire(0);
        int active_now = st.slots.snapshot().first;
        st.metrics.note_concurrency(active_now);
        bool saw_batch = active_now >= 2;
        stats.wait_ms = wait_ms;
        std::string ierr;
        bool ok = ipc_generate(st.sock_path, prompt_ids, ip, -1,
            [&](const std::vector<int32_t>& burst) {
                gen_ids.insert(gen_ids.end(), burst.begin(), burst.end());
                return true;
            }, stats, ierr);
        st.slots.release();
        if (stats.evicted) {
            send_evicted_json(cfd);
            return;
        }
        if (!ok) {
            send_json(cfd, 502, "Bad Gateway", make_error_body(ierr, "server_error"));
            return;
        }
        stats.saw_batch = saw_batch;
        st.metrics.record(prompt_ids.size(), gen_ids.size(), stats, saw_batch);
        std::string gen_text = st.tok.decode(gen_ids, skip_special);
        std::string matched_stop;
        gen_text = apply_stops(gen_text, matched_stop);
        std::string text;
        if (want_echo) {
            std::string p_txt = have_prompt_str ? prompt_str_orig : st.tok.decode(prompt_ids, false);
            text = p_txt + gen_text;
        } else {
            text = gen_text;
        }
        bool stop_hit = !matched_stop.empty() ||
                        (!ignore_eos && !gen_ids.empty() &&
                         (gen_ids.back() == st.tok.id_eos || gen_ids.back() == 248044 || gen_ids.back() == 248046));
        const char* finish_reason = stop_hit ? "stop" : "length";
        std::string body = "{\"id\":\"" + req_id + "\",\"object\":\"text_completion\",\"created\":" +
                           std::to_string(created) + ",\"model\":\"" + json_escape(model) +
                           "\",\"choices\":[{\"index\":0,\"text\":\"" + json_escape(text) +
                           "\",\"finish_reason\":\"" + finish_reason + "\"";
        if (want_lps) {
            const std::vector<float>& plps = stats.prompt_lps;
            if (want_echo && lp_j && lp_j->type != JVal::NUL) {
                body += ",\"logprobs\":{\"token_logprobs\":[null";
                size_t end_idx = std::min(plps.size(), prompt_ids.size() + gen_ids.size());
                for (size_t i = 1; i < end_idx; ++i) body += "," + json_float_fmt((double)plps[i]);
                body += "]}";
            }
            if (want_prompt_lp_field) {
                body += ",\"prompt_logprobs\":[null";
                size_t end_idx = std::min(prompt_ids.size(), plps.size());
                for (size_t i = 1; i < end_idx; ++i) {
                    body += ",{\"" + std::to_string(prompt_ids[i]) + "\":{\"logprob\":" +
                            json_float_fmt((double)plps[i]) + "}}";
                }
                body += "]";
            }
        }
        body += "}],\"usage\":" + build_usage_json(prompt_ids.size(), gen_ids.size(), stats) + "}";
        send_json(cfd, 200, "OK", body);
        return;
    }

    // streaming SSE for /v1/completions
    if (!send_sse_headers(cfd)) return;
    double wait_ms = st.slots.acquire(0);
    int active_now = st.slots.snapshot().first;
    st.metrics.note_concurrency(active_now);
    bool saw_batch = active_now >= 2;

    std::vector<int32_t> gen_ids;
    IdTextStream id_stream(st.tok, skip_special);
    StopFilter stop_filter(stop_seqs);
    bool stop_hit = false;
    std::string matched_stop;
    bool client_ok = true;
    auto send_frame = [&](const std::string& js) -> bool {
        std::string frame = "data: " + js + "\n\n";
        if (!send_sse_chunk(cfd, frame)) { client_ok = false; return false; }
        return true;
    };
    IpcStats stats;
    stats.wait_ms = wait_ms;
    std::string ierr;
    bool ok = ipc_generate(st.sock_path, prompt_ids, ip, cfd,
        [&](const std::vector<int32_t>& burst) -> bool {
            for (int32_t tid : burst) {
                gen_ids.push_back(tid);
                if (stop_hit) continue;
                std::string text_delta = id_stream.push({tid});
                if (text_delta.empty()) continue;
                auto res = stop_filter.feed(text_delta);
                const std::string& emit = res.first;
                if (!res.second.empty()) {
                    stop_hit = true;
                    matched_stop = res.second;
                }
                if (!emit.empty()) {
                    std::string chunk = "{\"id\":\"" + req_id + "\",\"object\":\"text_completion\",\"created\":" +
                                        std::to_string(created) + ",\"model\":\"" + json_escape(model) +
                                        "\",\"choices\":[{\"index\":0,\"text\":\"" + json_escape(emit) +
                                        "\",\"token_ids\":[" + std::to_string(tid) + "],\"finish_reason\":null}]}";
                    if (!send_frame(chunk)) return false;
                }
            }
            return client_ok;
        }, stats, ierr);
    st.slots.release();
    if (!ok || !client_ok) {
        if (stats.evicted && client_ok) {
            if (send_frame(make_evict_body())) send_sse_end(cfd);
        }
        return;
    }
    stats.saw_batch = saw_batch;
    std::string tail = id_stream.flush();
    auto tail_res = stop_filter.feed(tail);
    std::string emit_tail = tail_res.first;
    if (!tail_res.second.empty()) { stop_hit = true; matched_stop = tail_res.second; }
    emit_tail += stop_filter.flush();
    if (!emit_tail.empty()) {
        std::string chunk = "{\"id\":\"" + req_id + "\",\"object\":\"text_completion\",\"created\":" +
                            std::to_string(created) + ",\"model\":\"" + json_escape(model) +
                            "\",\"choices\":[{\"index\":0,\"text\":\"" + json_escape(emit_tail) +
                            "\",\"finish_reason\":null}]}";
        send_frame(chunk);
    }
    st.metrics.record(prompt_ids.size(), gen_ids.size(), stats, saw_batch);
    bool hit_eos = !ignore_eos && !gen_ids.empty() &&
                   (gen_ids.back() == st.tok.id_eos || gen_ids.back() == 248044 || gen_ids.back() == 248046);
    const char* finish_reason = (stop_hit || hit_eos) ? "stop" : "length";
    if (client_ok &&
        send_frame("{\"id\":\"" + req_id + "\",\"object\":\"text_completion\",\"created\":" +
                   std::to_string(created) + ",\"model\":\"" + json_escape(model) +
                   "\",\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":\"" + std::string(finish_reason) + "\"}]}") &&
        send_frame("{\"id\":\"" + req_id + "\",\"object\":\"text_completion\",\"created\":" +
                   std::to_string(created) + ",\"model\":\"" + json_escape(model) + "\",\"choices\":[],\"usage\":" +
                   build_usage_json(prompt_ids.size(), gen_ids.size(), stats) + "}")) {
        if (send_sse_chunk(cfd, "data: [DONE]\n\n", 14)) send_sse_end(cfd);
    }
}

// ============================================================================
// Other endpoints
// ============================================================================
static void handle_tokenize(ServerState& st, int cfd, const HttpRequest& req) {
    JVal root;
    {
        JsonParser jp(req.body.data(), req.body.size());
        if (!jp.parse(root) || root.type != JVal::OBJ) {
            send_json(cfd, 400, "Bad Request", make_error_body("invalid JSON body"));
            return;
        }
    }
    const JVal* pj = root.has("prompt") ? root.find("prompt") : root.find("content");
    std::string prompt;
    if (pj) {
        if (pj->type == JVal::INT_ARR) {
            // Pre-tokenized integer list has no string items for /tokenize string concatenation.
        } else if (pj->type == JVal::ARR) {
            for (const auto& x : pj->arr) if (x.type == JVal::STR) prompt += x.str;
        } else if (pj->type == JVal::STR) {
            prompt = pj->str;
        } else if (pj->type == JVal::NUL) {
            prompt = "None";
        } else {
            prompt = jval_to_py_str(pj);
        }
    }
    bool add_special = false;
    const JVal* ast = root.find("add_special_tokens");
    if (!ast) ast = root.find("add_special");
    if (ast) add_special = jval_truthy(ast);
    (void)add_special;
    std::vector<int32_t> ids = st.tok.encode_text(prompt, true);
    std::string body;
    body.reserve(ids.size() * 7 + 160);
    body += "{\"tokens\":[";
    for (size_t i = 0; i < ids.size(); ++i) {
        if (i) body.push_back(',');
        append_int32_fast(body, ids[i]);
    }
    body += "],\"count\":";
    append_int32_fast(body, (int32_t)ids.size());
    body += ",\"n_tokens\":";
    append_int32_fast(body, (int32_t)ids.size());
    body += ",\"max_model_len\":";
    append_int32_fast(body, (int32_t)st.max_ctx);
    body.push_back('}');
    send_json(cfd, 200, "OK", body);
}

// Does a live process still hold the engine's IPC socket? A datagram connect to the engine's stream
// socket never reaches its listen queue: Linux answers EPROTOTYPE while the socket is open, however
// busy the engine is, and ECONNREFUSED once only the file is left behind by an exited engine.
static bool engine_socket_alive(const std::string& sock_path) {
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    if (sock_path.size() >= sizeof(addr.sun_path)) return false;
    std::snprintf(addr.sun_path, sizeof(addr.sun_path), "%s", sock_path.c_str());
    int fd = ::socket(AF_UNIX, SOCK_DGRAM | SOCK_CLOEXEC, 0);
    if (fd < 0) return true;  // out of descriptors says nothing about the engine
    const int rc = ::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr));
    const int e = errno;
    ::close(fd);
    return rc == 0 || (e != ECONNREFUSED && e != ENOENT);
}

static void handle_health(ServerState& st, int cfd) {
    const bool alive = engine_socket_alive(st.sock_path);
    auto snap = st.slots.snapshot();
    std::string body = std::string("{\"status\":\"") + (alive ? "ok" : "engine_unavailable") +
                       "\",\"model\":\"" + json_escape(st.served_model_name) +
                       "\",\"ipc_sock\":\"" + json_escape(st.sock_path) +
                       "\",\"max_batch\":" + std::to_string(st.max_batch) +
                       ",\"active_requests\":" + std::to_string(snap.first) +
                       ",\"waiting_requests\":" + std::to_string(snap.second) + "}";
    send_json(cfd, alive ? 200 : 503, alive ? "OK" : "Service Unavailable", body);
}

static void handle_models(ServerState& st, int cfd) {
    std::string body = "{\"object\":\"list\",\"data\":[{\"id\":\"" + json_escape(st.served_model_name) +
        "\",\"object\":\"model\",\"owned_by\":\"aldrise-q4-engine\",\"max_model_len\":" + std::to_string(st.max_ctx) +
        ",\"modalities\":[\"text\",\"image\",\"video\"],\"input_modalities\":[\"text\",\"image\",\"video\"],"
        "\"output_modalities\":[\"text\"],\"capabilities\":{\"vision\":true,\"image\":true,\"video\":true,\"tools\":true,"
        "\"tool_call\":true,\"reasoning\":true},\"architecture\":{\"modality\":\"text+image+video->text\","
        "\"input_modalities\":[\"text\",\"image\",\"video\"],\"output_modalities\":[\"text\"]}}]}";
    send_json(cfd, 200, "OK", body);
}

static void handle_metrics(ServerState& st, int cfd) {
    auto snap = st.slots.snapshot();
    std::string body = st.metrics.render_prometheus(snap.first, snap.second);
    send_text(cfd, 200, "OK", "text/plain; version=0.0.4", body);
}

static void handle_client(ServerState* st, int cfd) {
    int nodelay = 1;
    setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
    timeval tv;
    tv.tv_sec = 120;
    tv.tv_usec = 0;
    setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

    HttpRequest req;
    if (!parse_http_request(cfd, req)) { ::close(cfd); return; }

    if (req.method == "OPTIONS") {
        const char* hdr =
            "HTTP/1.1 204 No Content\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
            "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
            "Connection: close\r\n\r\n";
        send_all_fd(cfd, hdr, std::strlen(hdr));
        ::close(cfd);
        return;
    }
    if (req.method == "GET" && (req.path == "/health" || req.path == "/v1/health")) {
        handle_health(*st, cfd);
    } else if (req.method == "GET" && req.path == "/metrics") {
        handle_metrics(*st, cfd);
    } else if (req.method == "GET" && req.path == "/v1/models") {
        handle_models(*st, cfd);
    } else if (req.method == "POST" && (req.path == "/tokenize" || req.path == "/v1/tokenize")) {
        handle_tokenize(*st, cfd, req);
    } else if (req.method == "POST" && req.path == "/v1/chat/completions") {
        handle_chat_completions(*st, cfd, req);
    } else if (req.method == "POST" && req.path == "/v1/completions") {
        handle_completions(*st, cfd, req);
    } else {
        send_json(cfd, 404, "Not Found", make_error_body("not found"));
    }
    ::close(cfd);
}

// ============================================================================
// --test-tokenizer mode
// ============================================================================
static std::string messages_to_json(const std::vector<ChatMessage>& msgs) {
    std::string out = "[";
    for (size_t i = 0; i < msgs.size(); ++i) {
        if (i) out += ",";
        out += "{\"role\":\"" + json_escape(msgs[i].role) + "\",\"content\":\"" +
               json_escape(msgs[i].content) + "\"";
        if (msgs[i].has_reasoning_content) {
            out += ",\"reasoning_content\":\"" + json_escape(msgs[i].reasoning_content) + "\"";
        }
        out += "}";
    }
    out += "]";
    return out;
}

static int run_test_tokenizer(const Qwen4Tokenizer& tok) {
    struct Case {
        std::string name;
        std::vector<ChatMessage> msgs;
        bool has_enable;
        bool enable;
    };
    std::vector<Case> cases;
    {
        Case c; c.name = "thinking_true"; c.has_enable = true; c.enable = true;
        c.msgs.push_back({"user", "Hello! Explain why the sky is blue in two sentences.", false, "", {}, "", {}});
        cases.push_back(c);
    }
    {
        Case c; c.name = "thinking_false"; c.has_enable = true; c.enable = false;
        c.msgs.push_back({"user", "What is 17 * 23? Answer with just the number.", false, "", {}, "", {}});
        cases.push_back(c);
    }
    {
        Case c; c.name = "multi_turn"; c.has_enable = true; c.enable = true;
        c.msgs.push_back({"system", "You are a helpful assistant.", false, "", {}, "", {}});
        c.msgs.push_back({"user", "What is the capital of France?", false, "", {}, "", {}});
        c.msgs.push_back({"assistant", "Paris.", false, "", {}, "", {}});
        c.msgs.push_back({"user", "And of Japan?", false, "", {}, "", {}});
        cases.push_back(c);
    }
    {
        Case c; c.name = "cpp_code"; c.has_enable = true; c.enable = true;
        std::string code =
            "Fix this C++ code and explain the bug:\n"
            "```cpp\n"
            "#include <iostream>\n"
            "\n"
            "int main() {\n"
            "\tint x[4] = {1, 2, 3, 4};\n"
            "\tfor (int i = 0; i <= 4; ++i) {\n"
            "\t\tstd::cout << \"x[\" << i << \"] = \" << x[i] << \"\\n\";\n"
            "\t}\n"
            "\treturn 0;\n"
            "}\n"
            "```\n"
            "It's supposed to print all four elements.";
        c.msgs.push_back({"user", code, false, "", {}, "", {}});
        cases.push_back(c);
    }
    for (const auto& c : cases) {
        ChatTemplateOptions opts;
        opts.has_enable_thinking = c.has_enable;
        opts.enable_thinking = c.enable;
        opts.has_reasoning_effort = false;
        opts.add_generation_prompt = true;
        std::vector<int32_t> ids;
        bool ends_think = false;
        std::string err;
        if (!tok.encode_chat(c.msgs, opts, ids, ends_think, err)) {
            std::fprintf(stderr, "[test-tokenizer] error on %s: %s\n", c.name.c_str(), err.c_str());
            return 1;
        }
        std::string line = "{\"name\":\"" + c.name + "\",\"messages\":" + messages_to_json(c.msgs) +
                           ",\"enable_thinking\":" + (c.has_enable ? (c.enable ? "true" : "false") : "null") +
                           ",\"reasoning_effort\":null,\"prompt_ends_with_think\":" +
                           (ends_think ? "true" : "false") + ",\"ids\":[";
        for (size_t i = 0; i < ids.size(); ++i) {
            if (i) line += ",";
            line += std::to_string(ids[i]);
        }
        line += "]}";
        std::printf("%s\n", line.c_str());
    }
    return 0;
}

static int run_bench_tokenizer(const Qwen4Tokenizer& tok, const std::string& corpus_path) {
    std::string raw;
    if (!read_entire_file(corpus_path.c_str(), raw) || raw.empty()) {
        std::fprintf(stderr, "[bench-tokenizer] failed to read %s\n", corpus_path.c_str());
        return 1;
    }
    std::printf("=== ALDRISE Native ARMv9 Qwen4Tokenizer + Fast INT_ARR Benchmark (%zu bytes) ===\n", raw.size());

    // 1. Legacy single-thread baseline + 100% bit-for-bit parity audit
    double t0 = monotonic_ms();
    std::vector<int32_t> ref_ids = tok.encode_text_legacy(raw, true);
    double legacy_ms = monotonic_ms() - t0;

    tok.clear_memo();
    double t1 = monotonic_ms();
    std::vector<int32_t> cold_ids = tok.encode_text(raw, true);
    double cold_ms = monotonic_ms() - t1;

    double t2 = monotonic_ms();
    std::vector<int32_t> warm_ids = tok.encode_text(raw, true);
    double warm_ms = monotonic_ms() - t2;

    // Best of 3 warm runs (steady-state Turn 2..N agent loop)
    for (int r = 0; r < 2; ++r) {
        double ts = monotonic_ms();
        std::vector<int32_t> w2 = tok.encode_text(raw, true);
        double dt = monotonic_ms() - ts;
        if (dt < warm_ms) warm_ms = dt;
        if (w2 != ref_ids) {
            std::fprintf(stderr, "PARITY FAILURE on warm repeat!\n");
            return 2;
        }
    }

    if (cold_ids != ref_ids || warm_ids != ref_ids) {
        std::fprintf(stderr, "PARITY FAILURE: ref=%zu cold=%zu warm=%zu\n",
                     ref_ids.size(), cold_ids.size(), warm_ids.size());
        size_t lim = std::min(ref_ids.size(), cold_ids.size());
        for (size_t i = 0; i < lim; ++i) {
            if (ref_ids[i] != cold_ids[i]) {
                std::fprintf(stderr, "First mismatch at token %zu: ref=%d vs new=%d\n",
                             i, ref_ids[i], cold_ids[i]);
                break;
            }
        }
        return 2;
    }

    double ntok = (double)ref_ids.size();
    std::printf("[Parity] 100.000%% BIT-EXACT (%zu tokens, 0 mismatches)\n", ref_ids.size());
    std::printf("[Raw Text Encode] Legacy 1-core : %8.2f ms (%7.2f M tok/s)\n",
                legacy_ms, (ntok / (legacy_ms * 1000.0)));
    std::printf("[Raw Text Encode] New Cold-Memo : %8.2f ms (%7.2f M tok/s, %5.2fx speedup)\n",
                cold_ms, (ntok / (cold_ms * 1000.0)), legacy_ms / std::max(0.001, cold_ms));
    std::printf("[Raw Text Encode] New Warm-Memo : %8.2f ms (%7.2f M tok/s, %5.2fx speedup)\n",
                warm_ms, (ntok / (warm_ms * 1000.0)), legacy_ms / std::max(0.001, warm_ms));

    // 2. Multi-turn 50-message Chat (`encode_chat`) parity & speed
    std::vector<ChatMessage> chat_msgs;
    size_t n_turns = 50;
    size_t slice = raw.size() / n_turns;
    for (size_t i = 0; i < n_turns; ++i) {
        ChatMessage m;
        m.role = (i % 2 == 0) ? "user" : "assistant";
        size_t off = i * slice;
        size_t len = (i + 1 == n_turns) ? (raw.size() - off) : slice;
        m.content = raw.substr(off, len);
        chat_msgs.push_back(std::move(m));
    }
    ChatTemplateOptions copts;
    copts.has_enable_thinking = true;
    copts.enable_thinking = true;
    std::vector<int32_t> chat_ids;
    bool ends_think = false;
    std::string cerr;
    double tc0 = monotonic_ms();
    if (!tok.encode_chat(chat_msgs, copts, chat_ids, ends_think, cerr)) {
        std::fprintf(stderr, "encode_chat error: %s\n", cerr.c_str());
        return 3;
    }
    double chat_warm_ms = monotonic_ms() - tc0;
    std::printf("[50-Turn Chat]    Warm Turn TTFT: %8.2f ms (%7.2f M tok/s across %zu chat tokens)\n",
                chat_warm_ms, ((double)chat_ids.size() / (chat_warm_ms * 1000.0)), chat_ids.size());

    // 3. Pre-tokenized JSON integer array ("prompt": [id0, ...]) vs legacy JVal::ARR
    std::string json_fast = "{\"model\":\"Qwen/Qwen4-35B-A3B\",\"max_tokens\":1,\"prompt\":[";
    json_fast.reserve(ref_ids.size() * 7 + 128);
    for (size_t i = 0; i < ref_ids.size(); ++i) {
        if (i) json_fast.push_back(',');
        append_int32_fast(json_fast, ref_ids[i]);
    }
    json_fast += "]}";

    // Same payload under a non-fast key ("legacy_arr") to measure old JVal::ARR parser directly
    size_t brk = json_fast.find('[');
    std::string json_old = "{\"model\":\"Qwen/Qwen4-35B-A3B\",\"max_tokens\":1,\"legacy_arr\":[";
    json_old.reserve(json_fast.size() + 16);
    json_old.append(json_fast.data() + brk + 1, json_fast.size() - brk - 1);

    double tj_old0 = monotonic_ms();
    JVal root_old;
    {
        JsonParser jp_old(json_old.data(), json_old.size());
        if (!jp_old.parse(root_old)) { std::fprintf(stderr, "old JSON parse failed\n"); return 4; }
    }
    double json_old_ms = monotonic_ms() - tj_old0;

    double tj_new0 = monotonic_ms();
    JVal root_new;
    {
        JsonParser jp_new(json_fast.data(), json_fast.size());
        if (!jp_new.parse(root_new)) { std::fprintf(stderr, "new JSON parse failed\n"); return 4; }
    }
    double json_new_ms = monotonic_ms() - tj_new0;
    const JVal* p_new = root_new.find("prompt");
    if (!p_new || p_new->type != JVal::INT_ARR || p_new->int_arr != ref_ids) {
        std::fprintf(stderr, "INT_ARR parity mismatch!\n");
        return 4;
    }
    double old_mib = ((double)root_old.find("legacy_arr")->arr.capacity() * (double)sizeof(JVal)) / (1024.0 * 1024.0);
    double new_mib = ((double)p_new->int_arr.capacity() * (double)sizeof(int32_t)) / (1024.0 * 1024.0);
    std::printf("[JSON Int Array]  Legacy JVal   : %8.2f ms (%.1f MiB AST vector)\n", json_old_ms, old_mib);
    std::printf("[JSON Int Array]  Zero-JVal Fast: %8.2f ms (%.1f MiB int32 vec, %5.2fx speedup, -%.1f MiB heap)\n",
                json_new_ms, new_mib, json_old_ms / std::max(0.001, json_new_ms), old_mib - new_mib);
    return 0;
}

// ============================================================================
// main
// ============================================================================
static std::atomic<bool> g_stop{false};
static void signal_handler(int) { g_stop.store(true); }

static void print_usage() {
    std::fprintf(stderr,
        "Usage: aldrise_q4_http --ipc-sock PATH --tokenizer DIR_OR_JSON --host ADDR --port PORT\n"
        "         [--served-model-name NAME] [--default-rsm standard|block]\n"
        "         [--max-batch N] [--max-ctx N] [--test-tokenizer] [--bench-tokenizer FILE]\n");
}

} // namespace q4http

int main(int argc, char** argv) {
    using namespace q4http;
    std::string ipc_sock = "/tmp/q4_engine.sock";
    const char* env_tok = std::getenv("ALDRISE_TOKENIZER");
    std::string tokenizer = env_tok ? env_tok : "Qwen/Qwen4-35B-A3B";
    std::string served_model_name = "Qwen/Qwen4-35B-A3B";
    std::string default_rsm = "block";
    std::string host = "0.0.0.0";
    int port = 8014;
    int max_batch = 1;
    int max_ctx = 1048576;
    {
        const char* mc = std::getenv("ALDRISE_MAX_CTX");
        if (mc && *mc) max_ctx = std::atoi(mc);
    }
    bool test_tokenizer = false;
    std::string bench_tokenizer_file;

    auto need_val = [&](int& i, const std::string& arg, std::string& val, const std::string& flag) -> bool {
        size_t eq = arg.find('=');
        if (eq != std::string::npos) { val = arg.substr(eq + 1); return true; }
        if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", flag.c_str()); return false; }
        val = argv[++i];
        return true;
    };
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        std::string key = arg.substr(0, arg.find('='));
        std::string val;
        if (key == "--ipc-sock") { if (!need_val(i, arg, val, key)) return 2; ipc_sock = val; }
        else if (key == "--tokenizer") { if (!need_val(i, arg, val, key)) return 2; tokenizer = val; }
        else if (key == "--served-model-name") { if (!need_val(i, arg, val, key)) return 2; served_model_name = val; }
        else if (key == "--default-rsm") { if (!need_val(i, arg, val, key)) return 2; default_rsm = val; }
        else if (key == "--host") { if (!need_val(i, arg, val, key)) return 2; host = val; }
        else if (key == "--port") { if (!need_val(i, arg, val, key)) return 2; port = std::atoi(val.c_str()); }
        else if (key == "--max-batch") { if (!need_val(i, arg, val, key)) return 2; max_batch = std::atoi(val.c_str()); }
        else if (key == "--max-ctx") { if (!need_val(i, arg, val, key)) return 2; max_ctx = std::atoi(val.c_str()); }
        else if (key == "--test-tokenizer") { test_tokenizer = true; }
        else if (key == "--bench-tokenizer") { if (!need_val(i, arg, val, key)) return 2; bench_tokenizer_file = val; }
        else if (key == "--help" || key == "-h") { print_usage(); return 0; }
        else { std::fprintf(stderr, "unknown argument: %s\n", arg.c_str()); print_usage(); return 2; }
    }
    if (default_rsm != "block" && default_rsm != "standard") {
        std::fprintf(stderr, "--default-rsm must be standard or block\n");
        return 2;
    }
    if (max_batch < 1) max_batch = 1;
    if (max_batch > 64) max_batch = 64;
    if (max_ctx < 512) max_ctx = 512;

    Qwen4Tokenizer tok;
    std::string lerr;
    if (!tok.load(tokenizer, lerr)) {
        std::fprintf(stderr, "[aldrise_q4_http] tokenizer load failed: %s\n", lerr.c_str());
        return 1;
    }
    std::fprintf(stderr, "[aldrise_q4_http] Loaded tokenizer from %s (vocab_size=%d, id_eos=%d, think=%d/%d, tool_call=%d/%d)\n",
                 tok.loaded_path().c_str(), tok.vocab_size(), tok.id_eos,
                 tok.id_think_start, tok.id_think_end, tok.id_tool_call_start, tok.id_tool_call_end);
    if (test_tokenizer) return run_test_tokenizer(tok);
    if (!bench_tokenizer_file.empty()) return run_bench_tokenizer(tok, bench_tokenizer_file);

    ServerState st(ipc_sock, served_model_name, default_rsm, max_batch, max_ctx);
    st.tok = tok;
    std::signal(SIGPIPE, SIG_IGN);
    struct sigaction sa;
    std::memset(&sa, 0, sizeof(sa));
    sa.sa_handler = signal_handler;
    sigaction(SIGINT, &sa, nullptr);
    sigaction(SIGTERM, &sa, nullptr);

    struct addrinfo hints;
    std::memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE;
    struct addrinfo* res = nullptr;
    std::string port_str = std::to_string(port);
    int gai = getaddrinfo(host.empty() ? nullptr : host.c_str(), port_str.c_str(), &hints, &res);
    if (gai != 0) {
        std::fprintf(stderr, "[aldrise_q4_http] getaddrinfo(%s) failed: %s\n", host.c_str(), gai_strerror(gai));
        return 1;
    }
    int listen_fd = -1;
    for (struct addrinfo* rp = res; rp; rp = rp->ai_next) {
        int fd = ::socket(rp->ai_family, rp->ai_socktype, rp->ai_protocol);
        if (fd < 0) continue;
        int one = 1;
        setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        if (::bind(fd, rp->ai_addr, rp->ai_addrlen) == 0) {
            listen_fd = fd;
            break;
        }
        ::close(fd);
    }
    freeaddrinfo(res);
    if (listen_fd < 0) {
        std::fprintf(stderr, "[aldrise_q4_http] bind(%s:%d) failed: %s\n", host.c_str(), port, std::strerror(errno));
        return 1;
    }
    if (::listen(listen_fd, 64) < 0) {
        std::fprintf(stderr, "[aldrise_q4_http] listen() failed: %s\n", std::strerror(errno));
        ::close(listen_fd);
        return 1;
    }
    std::fprintf(stderr, "[aldrise_q4_http] listening on %s:%d -> ipc %s (max_batch=%d, max_ctx=%d)\n",
                 host.c_str(), port, ipc_sock.c_str(), max_batch, max_ctx);
    std::fflush(stderr);

    while (!g_stop.load()) {
        pollfd pfd;
        pfd.fd = listen_fd;
        pfd.events = POLLIN;
        pfd.revents = 0;
        int pr = ::poll(&pfd, 1, 200);
        if (pr <= 0) continue;
        if (!(pfd.revents & POLLIN)) continue;
        int cfd = ::accept(listen_fd, nullptr, nullptr);
        if (cfd < 0) continue;
        std::thread t([&st, cfd]() { handle_client(&st, cfd); });
        t.detach();
    }
    ::close(listen_fd);
    return 0;
}
