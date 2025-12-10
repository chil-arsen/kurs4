// sharding_demo.cpp
// Demonstration of horizontal data distribution (sharding) strategies in C++
// - Range-based sharding
// - Hash-based sharding
// - Directory-based sharding (catalog mapping)
// Educational, in-memory simulation
//
// Compile (g++): g++ -std=c++17 -O2 sharding_demo.cpp -o sharding_demo
// Run: ./sharding_demo

#include <bits/stdc++.h>
#include <optional>
using namespace std;

/*
 * Simple Record structure
 */
struct Record {
    long long id;         // sharding key (e.g., user_id)
    string payload;       // arbitrary payload
};

/*
 * Abstract Shard interface - a shard holds Records
 */
class Shard {
public:
    string name;
    Shard(string n): name(n) {}
    virtual ~Shard() = default;

    // store record into shard (overwrite if exists)
    virtual void put(const Record& r) {
        store[r.id] = r;
    }

    // get record by id; return optional
    virtual optional<Record> get(long long id) const {
        auto it = store.find(id);
        if (it == store.end()) return nullopt;
        return it->second;
    }

    // remove record by id; returns true if removed
    virtual bool remove(long long id) {
        return store.erase(id) > 0;
    }

    // iterate and print
    virtual void print_contents() const {
        cout << "Shard '" << name << "' contents (" << store.size() << "):\n";
        for (auto const& kv : store) {
            cout << "  id=" << kv.first << ", payload=\"" << kv.second.payload << "\"\n";
        }
    }

    // return number of records
    size_t size() const { return store.size(); }

    // collect all ids in shard
    vector<long long> keys() const {
        vector<long long> v;
        v.reserve(store.size());
        for (auto const& kv : store) v.push_back(kv.first);
        sort(v.begin(), v.end());
        return v;
    }

protected:
    unordered_map<long long, Record> store;
};


/*
 * Range-based shard manager
 * - Maintains contiguous key ranges assigned to shards
 * - Each shard has an inclusive [lo, hi] range
 *
 * Note: This is a simple simulation: ranges are non-overlapping and cover
 *       parts of the keyspace. If a key doesn't fall into any range, it is rejected.
 */
class RangeShardManager {
public:
    struct Range {
        long long lo, hi; // inclusive
        shared_ptr<Shard> shard;
    };

    // add a new shard with range [lo, hi]
    void add_range(long long lo, long long hi, shared_ptr<Shard> shard) {
        if (lo > hi) throw runtime_error("invalid range");
        // naive overlap check
        for (auto const& r : ranges) {
            if (!(hi < r.lo || lo > r.hi)) {
                throw runtime_error("range overlap with existing range");
            }
        }
        ranges.push_back({lo, hi, shard});
        sort(ranges.begin(), ranges.end(), [](auto const& a, auto const& b){ return a.lo < b.lo; });
    }

    // find shard for key (returns nullptr if none)
    shared_ptr<Shard> route(long long key) {
        // binary search
        int l = 0, r = (int)ranges.size() - 1;
        while (l <= r) {
            int m = (l + r) / 2;
            if (key < ranges[m].lo) r = m - 1;
            else if (key > ranges[m].hi) l = m + 1;
            else return ranges[m].shard;
        }
        return nullptr;
    }

    bool put(const Record& rec) {
        auto s = route(rec.id);
        if (!s) return false;
        s->put(rec);
        return true;
    }

    optional<Record> get(long long id) {
        auto s = route(id);
        if (!s) return nullopt;
        return s->get(id);
    }

    bool remove(long long id) {
        auto s = route(id);
        if (!s) return false;
        return s->remove(id);
    }

    void print_layout() const {
        cout << "RangeShardManager layout (" << ranges.size() << " ranges):\n";
        for (auto const& r : ranges) {
            cout << "  [" << r.lo << ", " << r.hi << "] -> shard '" << r.shard->name << "' (size=" << r.shard->size() << ")\n";
        }
    }

    // For demonstration: reassign a range from one shard to another shard (migrate records)
    void migrate_range(long long lo, long long hi, shared_ptr<Shard> target) {
        // find matching ranges to migrate from; if a larger range exists we'll move matching keys
        vector<pair<Range*, vector<long long>>> toMove;
        for (auto &r : ranges) {
            if (r.hi < lo || r.lo > hi) continue;
            // we will move any keys in r.shard that are within [lo,hi]
            vector<long long> ids;
            for (auto id : r.shard->keys()) {
                if (id >= lo && id <= hi) ids.push_back(id);
            }
            toMove.push_back({&r, move(ids)});
        }
        for (auto &p : toMove) {
            auto fromShard = p.first->shard;
            for (auto id : p.second) {
                auto recOpt = fromShard->get(id);
                if (recOpt) {
                    target->put(*recOpt);
                    fromShard->remove(id);
                }
            }
        }
        cout << "Migrated keys in [" << lo << "," << hi << "] to shard '" << target->name << "'\n";
    }

private:
    vector<Range> ranges;
};


/*
 * Hash-based shard manager
 * - Uses hash(key) mod N for routing
 * - When rebalancing (changing N), records must be redistributed (simulated with 'rehash_to' method)
 */
class HashShardManager {
public:
    HashShardManager(size_t n = 0) { if (n>0) resize(n); }

    void resize(size_t n) {
        if (n == 0) throw runtime_error("must have at least one shard");
        vector<shared_ptr<Shard>> newvec;
        newvec.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            // generate default shard names if not provided
            string name = "hash_shard_" + to_string(i);
            newvec.push_back(make_shared<Shard>(name));
        }
        // attempt to rehash existing data into new vector (preserve data)
        if (!shards.empty()) {
            // collect all records
            vector<Record> all;
            for (auto &s : shards) {
                for (auto id : s->keys()) {
                    auto r = s->get(id);
                    if (r) all.push_back(*r);
                }
            }
            shards = newvec;
            // repopulate
            for (auto &r : all) {
                put(r);
            }
        } else {
            shards = newvec;
        }
    }

    // set shards directly (useful to name them)
    void set_shards(const vector<shared_ptr<Shard>>& s) {
        shards = s;
    }

    shared_ptr<Shard> route(long long key) {
        if (shards.empty()) return nullptr;
        size_t h = hash_key(key) % shards.size();
        return shards[h];
    }

    bool put(const Record& rec) {
        auto s = route(rec.id);
        if (!s) return false;
        s->put(rec);
        return true;
    }

    optional<Record> get(long long id) {
        auto s = route(id);
        if (!s) return nullopt;
        return s->get(id);
    }

    bool remove(long long id) {
        auto s = route(id);
        if (!s) return false;
        return s->remove(id);
    }

    void print_layout() const {
        cout << "HashShardManager layout (N=" << shards.size() << "):\n";
        for (size_t i = 0; i < shards.size(); ++i) {
            cout << "  [" << i << "] -> shard '" << shards[i]->name << "' (size=" << shards[i]->size() << ")\n";
        }
    }

    // simulate rehashing data to new shard count (or new shard set)
    void rehash_to(size_t newN) {
        if (newN == 0) throw runtime_error("newN must be > 0");
        vector<Record> all;
        for (auto &s : shards) {
            for (auto id : s->keys()) {
                auto r = s->get(id);
                if (r) all.push_back(*r);
            }
        }
        // create new shard containers
        vector<shared_ptr<Shard>> newshards;
        newshards.reserve(newN);
        for (size_t i = 0; i < newN; ++i) {
            string nm = "hash_shard_" + to_string(i);
            newshards.push_back(make_shared<Shard>(nm));
        }
        shards = newshards;
        // re-insert (will use new modulus)
        for (auto &r : all) put(r);
        cout << "Rehashed all data to " << newN << " shards.\n";
    }

private:
    vector<shared_ptr<Shard>> shards;
    static size_t hash_key(long long k) {
        // a simple 64-bit mix (std::hash for demonstration)
        return std::hash<long long>{}(k);
    }
};


/*
 * Directory-based shard manager (catalog)
 * - Maintains an explicit mapping from key -> shard id (catalog)
 * - Very flexible: any key can be assigned to any shard
 * - Requires storing the directory; here simulated in-memory
 */
class DirectoryShardManager {
public:
    // set physical shards
    void set_shards(const vector<shared_ptr<Shard>>& s) {
        shards = s;
    }

    // map a specific key to a specific shard index
    void map_key_to_shard(long long key, size_t shardIndex) {
        if (shardIndex >= shards.size()) throw runtime_error("invalid shard index");
        directory[key] = shardIndex;
    }

    // route
    shared_ptr<Shard> route(long long key) {
        auto it = directory.find(key);
        if (it == directory.end()) return nullptr;
        return shards[it->second];
    }

    bool put(const Record& rec) {
        auto s = route(rec.id);
        if (!s) return false;
        s->put(rec);
        return true;
    }

    optional<Record> get(long long id) {
        auto s = route(id);
        if (!s) return nullopt;
        return s->get(id);
    }

    bool remove(long long id) {
        auto s = route(id);
        if (!s) return false;
        return s->remove(id);
    }

    // reassign a key to new shard (and migrate data)
    bool reassign_key(long long key, size_t newShardIndex) {
        auto it = directory.find(key);
        if (it == directory.end()) return false;
        size_t oldIdx = it->second;
        if (oldIdx == newShardIndex) return true;
        if (newShardIndex >= shards.size()) throw runtime_error("invalid shard index");
        auto oldShard = shards[oldIdx];
        auto newShard = shards[newShardIndex];
        auto recOpt = oldShard->get(key);
        if (recOpt) {
            newShard->put(*recOpt);
            oldShard->remove(key);
        }
        directory[key] = newShardIndex;
        return true;
    }

    void print_layout() const {
        cout << "DirectoryShardManager layout (directory size=" << directory.size() << "):\n";
        // print counts per shard
        for (size_t i = 0; i < shards.size(); ++i) {
            cout << "  [" << i << "] -> shard '" << shards[i]->name << "' (size=" << shards[i]->size() << ")\n";
        }
    }

    // convenience: build directory for a set of keys using a function
    template<typename F>
    void build_directory_for_keys(const vector<long long>& keys, F fnAssignIndex) {
        for (auto k : keys) {
            size_t idx = fnAssignIndex(k);
            if (idx >= shards.size()) throw runtime_error("assignment function returned invalid index");
            directory[k] = idx;
        }
    }

private:
    vector<shared_ptr<Shard>> shards;
    unordered_map<long long, size_t> directory;
};


/*
 * Example usage and demonstration in main()
 * - Insert multiple records
 * - Show routing and sizes
 * - Demonstrate migration/rehash
 */
int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    cout << "=== Sharding strategies demo ===\n\n";

    // Prepare some sample records
    vector<Record> sample;
    for (int i = 1; i <= 30; ++i) {
        sample.push_back(Record{ i, "User#" + to_string(i) + " payload" });
    }

    // -----------------------
    // 1) Range-based example
    // -----------------------
    cout << "--- Range-based sharding ---\n";
    RangeShardManager rsm;
    auto ra = make_shared<Shard>("rangeA");
    auto rb = make_shared<Shard>("rangeB");
    auto rc = make_shared<Shard>("rangeC");

    // assign ranges: [1,10], [11,20], [21,100]
    rsm.add_range(1,10, ra);
    rsm.add_range(11,20, rb);
    rsm.add_range(21,100, rc);

    // insert sample records
    for (auto &r : sample) rsm.put(r);

    rsm.print_layout();
    ra->print_contents();
    rb->print_contents();
    rc->print_contents();

    // migrate keys 5..15 to shard rc (simulate rebalancing)
    cout << "\nMigrating keys [5..15] to shard 'rangeC'...\n";
    rsm.migrate_range(5, 15, rc);
    rsm.print_layout();
    ra->print_contents();
    rb->print_contents();
    rc->print_contents();

    cout << "\n";

    // -----------------------
    // 2) Hash-based example
    // -----------------------
    cout << "--- Hash-based sharding ---\n";
    HashShardManager hsm(3);
    // name shards for clarity
    vector<shared_ptr<Shard>> hshards = { make_shared<Shard>("hash0"), make_shared<Shard>("hash1"), make_shared<Shard>("hash2") };
    hsm.set_shards(hshards);

    for (auto &r : sample) hsm.put(r);
    hsm.print_layout();
    for (auto &s : hshards) s->print_contents();

    // Simulate growth: rehash to 4 shards
    cout << "\nRehashing to 4 shards (this will redistribute data)...\n";
    hsm.rehash_to(4);
    hsm.print_layout();
    // print new shards
    // Note: HashShardManager created shards internally with default names; cannot access old hshards variable
    cout << "\n";

    // ---------------------------
    // 3) Directory-based example
    // ---------------------------
    cout << "--- Directory-based sharding ---\n";
    DirectoryShardManager dsm;
    auto d0 = make_shared<Shard>("dir0");
    auto d1 = make_shared<Shard>("dir1");
    auto d2 = make_shared<Shard>("dir2");
    vector<shared_ptr<Shard>> dshards = {d0,d1,d2};
    dsm.set_shards(dshards);

    // Build a directory that assigns odd ids -> dir0, ids % 3 == 0 -> dir1, others -> dir2
    vector<long long> keys;
    for (auto &r : sample) keys.push_back(r.id);
    dsm.build_directory_for_keys(keys, [](long long k)->size_t{
        if (k % 2 == 1) return 0;
        if (k % 3 == 0) return 1;
        return 2;
    });

    for (auto &r : sample) dsm.put(r);
    dsm.print_layout();
    for (auto &s : dshards) s->print_contents();

    // Demonstrate reassigning key 9 from dir0 to dir2
    cout << "\nReassigning key 9 from dir0 to dir2...\n";
    dsm.reassign_key(9, 2);
    dsm.print_layout();
    for (auto &s : dshards) s->print_contents();

    cout << "\n=== Demo finished ===\n";
    return 0;
}

