// Expectimax for a 4x4 board. The caller supplies all nonterminal leaf values.
using System;
using System.IO;
using System.Threading;
using System.Threading.Tasks;
using System.Globalization;

class ReachSearch {
    static readonly ulong[] left = new ulong[65536], right = new ulong[65536];
    static readonly ulong[] up = new ulong[65536], down = new ulong[65536];
    static float[] values;
    static double cutoff;
    const double Loss = -10000000.0;
    const int CacheMask = (1 << 16) - 1;
    class Cache {
        public ulong[] keys = new ulong[CacheMask + 1];
        public double[] values = new double[CacheMask + 1];
    }
    static readonly ThreadLocal<Cache> caches = new ThreadLocal<Cache>(() => new Cache());

    static int Reverse(int row) {
        return ((row & 15) << 12) | ((row & 240) << 4) | ((row >> 4) & 240) | ((row >> 12) & 15);
    }
    static ulong Column(int row) {
        return (ulong)(row & 15) | ((ulong)(row & 240) << 12) |
               ((ulong)(row & 3840) << 24) | ((ulong)(row & 61440) << 36);
    }
    static void BuildMoves() {
        for (int row = 0; row < 65536; row++) {
            int result = 0, pos = 0, pending = 0;
            for (int i = 0; i < 4; i++) {
                int tile = (row >> (4 * i)) & 15;
                if (tile == 0) continue;
                if (tile == pending) {
                    result |= Math.Min(15, tile + 1) << (4 * pos++);
                    pending = 0;
                } else {
                    if (pending != 0) result |= pending << (4 * pos++);
                    pending = tile;
                }
            }
            result |= pending << (4 * pos);
            int delta = row ^ result, reverse = Reverse(row);
            left[row] = (ulong)delta;
            right[reverse] = (ulong)Reverse(delta);
            up[row] = Column(delta);
            down[reverse] = Column(Reverse(delta));
        }
    }
    static ulong Transpose(ulong x) {
        ulong a = (x & 0xF0F00F0FF0F00F0FUL) |
                  ((x & 0x0000F0F00000F0F0UL) << 12) | ((x & 0x0F0F00000F0F0000UL) >> 12);
        return (a & 0xFF00FF0000FF00FFUL) | ((a & 0x00FF00FF00000000UL) >> 24) |
               ((a & 0x00000000FF00FF00UL) << 24);
    }
    static ulong Move(ulong b, ulong t, int action) {
        if ((action & 1) != 0) {
            ulong[] h = action == 3 ? left : right;
            return b ^ h[(ushort)b] ^ (h[(ushort)(b >> 16)] << 16) ^
                (h[(ushort)(b >> 32)] << 32) ^ (h[(ushort)(b >> 48)] << 48);
        }
        ulong[] v = action == 0 ? up : down;
        return b ^ v[(ushort)t] ^ (v[(ushort)(t >> 16)] << 4) ^
            (v[(ushort)(t >> 32)] << 8) ^ (v[(ushort)(t >> 48)] << 12);
    }
    static double RowSum(ulong b) {
        return (double)values[(ushort)b] + values[(ushort)(b >> 16)] +
               values[(ushort)(b >> 32)] + values[(ushort)(b >> 48)];
    }
    static double Leaf(ulong b) { return RowSum(b) + RowSum(Transpose(b)); }

    static double Player(ulong b, int moves, double prob, Cache cache) {
        ulong transposed = Transpose(b);
        double best = double.NegativeInfinity;
        for (int a = 0; a < 4; a++) {
            ulong next = Move(b, transposed, a);
            if (next == b) continue;
            double score = moves == 1 || prob < cutoff ? Leaf(next) : Chance(next, moves - 1, prob, cache);
            if (score > best) best = score;
        }
        return double.IsNegativeInfinity(best) ? Loss : best;
    }
    static double Chance(ulong b, int moves, double prob, Cache cache) {
        // At one remaining move the continuation is independent of branch probability.
        int slot = (int)((b ^ (b >> 29)) * 11400714819323198485UL >> 48);
        if (moves == 1 && cache.keys[slot] == b) return cache.values[slot];
        ulong holes = ~(b | (b >> 1) | (b >> 2) | (b >> 3)) & 0x1111111111111111UL;
        int n = 0;
        for (ulong x = holes; x != 0; x &= x - 1) n++;
        double sum = 0.0;
        while (holes != 0) {
            ulong cell = holes & (0UL - holes);
            holes ^= cell;
            sum += 0.9 * Player(b | cell, moves, prob * 0.9 / n, cache) +
                   0.1 * Player(b | (cell << 1), moves, prob * 0.1 / n, cache);
        }
        double value = n == 0 ? Loss : sum / n;
        if (moves == 1) { cache.keys[slot] = b; cache.values[slot] = value; }
        return value;
    }
    static void Main(string[] args) {
        CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
        int depth = int.Parse(args[0]), threads = int.Parse(args[2]);
        cutoff = double.Parse(args[1]);
        var read = new BinaryReader(Console.OpenStandardInput());
        var write = new BinaryWriter(Console.OpenStandardOutput());
        values = new float[65536];
        for (int i = 0; i < values.Length; i++) values[i] = read.ReadSingle();
        BuildMoves();
        var options = new ParallelOptions {MaxDegreeOfParallelism = threads};
        while (true) {
            int count;
            try { count = read.ReadInt32(); } catch (EndOfStreamException) { break; }
            ulong[] boards = new ulong[count];
            for (int i = 0; i < count; i++) boards[i] = read.ReadUInt64();
            double[] scores = new double[count * 4];
            Parallel.For(0, count, options, i => {
                ulong b = boards[i], t = Transpose(b);
                Cache c = caches.Value;
                for (int a = 0; a < 4; a++) {
                    ulong next = Move(b, t, a);
                    scores[4 * i + a] = next == b ? double.NegativeInfinity :
                        (depth == 1 ? Leaf(next) : Chance(next, depth - 1, 1, c));
                }
            });
            foreach (double s in scores) write.Write(s);
            write.Flush();
        }
    }
}
